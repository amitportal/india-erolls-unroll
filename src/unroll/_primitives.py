"""Low-level ruled-box geometry, crop trimming, CTC forward scoring, and ONNX CRNN batching.

Self-contained geometric layout, line-segmentation, and CPU ONNX CTC decoding
primitives for `unroll`.
"""

import cv2
import numpy as np

NOTRIM_PAD = 40


def _mask(gray):
    return cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 15, 10
    )


def find_boxes(img):
    """Return voter boxes as (x, y, w, h), sorted row by row, left to right."""
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    bw = _mask(gray)
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(20, w // 25), 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(20, h // 40)))
    hl = cv2.morphologyEx(bw, cv2.MORPH_OPEN, hk)
    vl = cv2.morphologyEx(bw, cv2.MORPH_OPEN, vk)
    grid = cv2.bitwise_or(hl, vl)
    cnts, _ = cv2.findContours(grid, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for contour in cnts:
        x, y, bw_box, bh_box = cv2.boundingRect(contour)
        if 0.25 * w < bw_box < 0.36 * w and 0.06 * h < bh_box < 0.16 * h:
            boxes.append((x, y, bw_box, bh_box))
    boxes.sort(key=lambda b: (b[1], b[0]))
    out = []
    for box in boxes:
        if any(abs(box[0] - other[0]) < 8 and abs(box[1] - other[1]) < 8 for other in out):
            continue
        out.append(box)
    rows = []
    for box in sorted(out, key=lambda b: b[1]):
        if rows and abs(rows[-1][0][1] - box[1]) < 0.02 * h:
            rows[-1].append(box)
        else:
            rows.append([box])
    return [box for row in rows for box in sorted(row, key=lambda b: b[0])]


def cells(gray):
    """Locate inner ruled cells (photo box and top-left serial/part boxes) inside an elector card."""
    h, w = gray.shape
    bw = _mask(gray)
    hl = cv2.morphologyEx(
        bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(10, w // 12), 1))
    )
    vl = cv2.morphologyEx(
        bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(8, h // 10)))
    )
    cnts, _ = cv2.findContours(cv2.bitwise_or(hl, vl), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for contour in cnts:
        x, y, cw, ch = cv2.boundingRect(contour)
        if cw > 0.9 * w:
            continue
        if cw > 0.08 * w and ch > 0.08 * h:
            if not any(abs(x - other[0]) < 5 and abs(y - other[1]) < 5 for other in out):
                out.append((x, y, cw, ch))
    photo = [c for c in out if c[3] > 0.4 * h and c[0] > 0.5 * w]
    small = sorted(
        [c for c in out if c[3] < 0.3 * h and c[1] < 0.3 * h and c[0] < 0.6 * w],
        key=lambda c: c[0],
    )
    return bw, (photo[0] if photo else None), small


def trim(im, margin=4, dark=None):
    """Trim a field crop tightly to its ink bounds after removing ruled borders."""
    if im.size == 0:
        return im
    bw = _mask(im)
    lines = cv2.morphologyEx(
        bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(8, im.shape[1] // 3), 1))
    )
    lines |= cv2.morphologyEx(
        bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(6, int(im.shape[0] * 0.8))))
    )
    ink = cv2.subtract(bw, lines)
    if dark is not None:
        ink[im >= dark] = 0
    cols = np.where(ink.sum(0) > 0)[0]
    if not len(cols):
        return im
    for _ in range(3):
        gaps = np.diff(cols)
        if len(cols) > 1 and gaps[-1] >= 20 and cols[-1] - cols[np.where(gaps >= 20)[0][-1] + 1] <= 5:
            cols = cols[: np.where(gaps >= 20)[0][-1] + 1]
        elif (
            len(cols) > 1
            and gaps[0] >= 20
            and np.where(gaps >= 20)[0][0] <= 5
            and cols[np.where(gaps >= 20)[0][0]] - cols[0] <= 5
        ):
            cols = cols[np.where(gaps >= 20)[0][0] + 1 :]
        else:
            break
    ink = ink[:, cols[0] : cols[-1] + 1]
    rows = np.where(ink.sum(1) > 0)[0]
    if not len(rows):
        return im
    x0, x1 = max(0, cols[0] - margin), min(im.shape[1], cols[-1] + 1 + margin)
    y0, y1 = max(0, rows[0] - margin), min(im.shape[0], rows[-1] + 1 + margin)
    return im[y0:y1, x0:x1]


def ctc_loglik(log_probs, labels):
    """Exact batched CTC forward log-likelihood for candidate label sequences (blank = 0)."""
    steps = log_probs.shape[0]
    count = len(labels)
    length = max(len(seq) for seq in labels) * 2 + 1
    ext = np.zeros((count, length), np.int64)
    lens = np.zeros(count, np.int64)
    skip = np.zeros((count, length), bool)
    for row, seq in enumerate(labels):
        expanded = [0]
        for symbol in seq:
            expanded += [symbol, 0]
        ext[row, : len(expanded)] = expanded
        lens[row] = len(expanded)
        for pos in range(2, len(expanded)):
            skip[row, pos] = expanded[pos] != 0 and expanded[pos] != expanded[pos - 2]
    neg = -1e30
    alpha = np.full((count, length), neg)
    alpha[:, 0] = log_probs[0, 0]
    alpha[:, 1] = log_probs[0, ext[:, 1]]
    alpha[lens < 2, 1] = neg
    for t in range(1, steps):
        emit = log_probs[t, ext]
        a1 = np.concatenate([np.full((count, 1), neg), alpha[:, :-1]], axis=1)
        a2 = np.concatenate([np.full((count, 2), neg), alpha[:, :-2]], axis=1)
        a2 = np.where(skip, a2, neg)
        peak = np.maximum(np.maximum(alpha, a1), a2)
        alpha = peak + np.log(np.exp(alpha - peak) + np.exp(a1 - peak) + np.exp(a2 - peak)) + emit
    idx = np.arange(count)
    last = alpha[idx, lens - 1]
    prev = np.where(lens >= 2, alpha[idx, np.maximum(lens - 2, 0)], neg)
    peak = np.maximum(last, prev)
    return peak + np.log(np.exp(last - peak) + np.exp(prev - peak))


def crnn_inputs(sess, ims, xst=1.0, trim_flag=True, wmin=0):
    """Prepare a width-padded float32 NCHW tensor batch for an ONNX CRNN session."""
    height = sess.get_inputs()[0].shape[2]
    height = height if isinstance(height, int) and height > 0 else 48
    xs = []
    for im in ims:
        padded = cv2.copyMakeBorder(im, 5, 5, 5, 5, cv2.BORDER_CONSTANT, value=255)
        width = min(int(800 * xst), max(8, int(padded.shape[1] * height / padded.shape[0] * xst)))
        resized = cv2.resize(padded, (width, height), interpolation=cv2.INTER_CUBIC)
        xs.append((255 - resized).astype(np.float32) / 255.0)
    max_w = max(wmin, (max(x.shape[1] for x in xs) + (0 if trim_flag else NOTRIM_PAD) + 3) // 4 * 4)
    batch = np.zeros((len(xs), 1, height, max_w), np.float32)
    for i, x in enumerate(xs):
        batch[i, 0, :, : x.shape[1]] = x
    return batch, xs


def crnn_batch(sess, inp, charset, ims, xst=1.0, trim_flag=True, wmin=0, keep_p=False, extra_inputs=None):
    """Run one ONNX CRNN batch with greedy CTC decoding (and optional per-frame probabilities)."""
    batch, xs = crnn_inputs(sess, ims, xst=xst, trim_flag=trim_flag, wmin=wmin)
    logits = sess.run(None, {inp: batch, **(extra_inputs or {})})[0]
    probs = np.exp(logits - logits.max(-1, keepdims=True))
    probs /= probs.sum(-1, keepdims=True)
    out = []
    for frame_probs, x in zip(probs, xs):
        if trim_flag:
            frame_probs = frame_probs[: x.shape[1] // 4 + 1]
        seq = frame_probs.argmax(-1)
        conf = 1.0
        chars, prev = [], 0
        for t, k in enumerate(seq):
            if k != prev and k != 0:
                chars.append(charset[k - 1])
                conf = min(conf, float(frame_probs[t, k]))
            prev = k
        text = "".join(chars)
        if keep_p:
            out.append((text, conf, (frame_probs.astype(np.float32), charset)))
        else:
            out.append((text, conf))
    return out
