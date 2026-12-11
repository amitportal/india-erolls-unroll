"""Fit role-conditioned CTC projections on real English electoral-roll images."""

import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
from random import Random
import shutil
from tempfile import TemporaryDirectory
import time

import cv2
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto
import onnxruntime as ort
from rapidfuzz.distance import Levenshtein
import torch

from .bench_visual import _roll_crops
from .layout import load_profile
from .model_hub import resolve_visual_model
from .train_word_ranker import _rolls
from .visual import ENGLISH_READER
from .word_ranker import RANKED_ROLES, normalize


ROLE_IDS = {name: i for i, name in enumerate(RANKED_ROLES, 1)}


class FrozenEncoder:
    """Expose the temporal features immediately before the deployed CTC head."""

    def __init__(self, directory):
        from ._primitives import crnn_inputs

        self.directory = directory
        self.model = onnx.load(directory / "crnn.onnx")
        graph = self.model.graph
        matrix, addition = graph.node[-2:]
        if matrix.op_type != "MatMul" or addition.op_type != "Add" or matrix.output[0] not in addition.input:
            raise ValueError("The base model does not end in the supported CTC projection")
        params = {p.name: numpy_helper.to_array(p).copy() for p in graph.initializer}
        self.weights = params[matrix.input[1]]
        self.bias = params[next(key for key in addition.input if key != matrix.output[0])]
        self.feature = matrix.input[0]
        self.output = graph.output[0].name
        self.charset = json.loads((directory / "charset.json").read_text())
        self.index = {char: i for i, char in enumerate(self.charset, 1)}
        self.space = self.index[" "]
        self.stretch = json.loads((directory / "arch.json").read_text()).get("xs", 1.0)
        model = onnx.ModelProto()
        model.CopyFrom(self.model)
        model.graph.ClearField("output")
        model.graph.output.append(helper.make_tensor_value_info(
            self.feature, TensorProto.FLOAT, ["batch", "frames", self.weights.shape[0]],
        ))
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.enable_cpu_mem_arena = False
        self.session = ort.InferenceSession(
            model.SerializeToString(), sess_options=options, providers=["CPUExecutionProvider"],
        )
        self.input = self.session.get_inputs()[0].name
        self.prepare = crnn_inputs

    def encode(self, images):
        # The same dimensions and white padding as the deployed VisualReader.
        order = sorted(range(len(images)), key=lambda i: images[i].shape[1] / images[i].shape[0])
        results = [None] * len(images)
        for start in range(0, len(order), 64):
            indices = order[start:start+64]
            batch, lines = self.prepare(self.session, [images[i] for i in indices], self.stretch)
            [sequences] = self.session.run(None, {self.input: batch})
            for i, line, features in zip(indices, lines, sequences, strict=True):
                results[i] = features[:line.shape[1]//4+1].astype(np.float16)
        return results

    def export(self, output, weights, bias):
        graph = self.model.graph
        graph.input.append(helper.make_tensor_value_info("field_role", TensorProto.INT64, ["batch"]))
        del graph.node[-2:]
        graph.initializer.extend((
            numpy_helper.from_array(weights.astype(np.float32), "field_ctc_weights"),
            numpy_helper.from_array(bias.astype(np.float32), "field_ctc_bias"),
            numpy_helper.from_array(np.array([1], np.int64), "field_unsqueeze"),
        ))
        graph.node.extend((
            helper.make_node("Gather", ["field_ctc_weights", "field_role"], ["field_matrix"], axis=0),
            helper.make_node("Gather", ["field_ctc_bias", "field_role"], ["field_bias"], axis=0),
            helper.make_node("Unsqueeze", ["field_bias", "field_unsqueeze"], ["field_bias_frames"]),
            helper.make_node("MatMul", [self.feature, "field_matrix"], ["field_logits"]),
            helper.make_node("Add", ["field_logits", "field_bias_frames"], [self.output]),
        ))
        onnx.checker.check_model(self.model)
        onnx.save(self.model, output / "crnn.onnx")
        for name in ("arch.json", "charset.json"):
            shutil.copyfile(self.directory / name, output / name)
        (output / "roles.json").write_text(json.dumps(ROLE_IDS, indent=2) + "\n")


def _load(encoder, rolls, cap):
    rows = []
    inputs = {}
    for pdf, aligned in rolls:
        meta = json.loads(aligned.with_name("summary.json").read_text())
        inputs[pdf.stem] = {key: meta[key] for key in ("source_sha256", "csv_sha256")}
        fields = []
        crops = []
        for role, target, pieces in _roll_crops(pdf, aligned, cap, refresh_layout=True):
            text = normalize(target)
            if role in ROLE_IDS and text and all(char in encoder.index for char in text):
                fields.append((ROLE_IDS[role], text, len(pieces)))
                crops.extend(pieces)
        encoded = iter(encoder.encode(crops))
        for role, text, count in fields:
            pieces = [next(encoded) for _ in range(count)]
            length = sum(len(piece) for piece in pieces) + count-1
            labels = [encoder.index[char] for char in text]
            if length < len(labels) + sum(a == b for a, b in zip(labels, labels[1:])):
                continue
            joined = np.zeros((length, encoder.weights.shape[0]), np.float16)
            boundaries = []
            offset = 0
            for i, piece in enumerate(pieces):
                if i:
                    boundaries.append(offset)
                    offset += 1
                joined[offset:offset+len(piece)] = piece
                offset += len(piece)
            rows.append((role, text, labels, joined, boundaries))
    return rows, inputs


def _batch(rows, device):
    frames = max(len(row[3]) for row in rows)
    batch = np.zeros((len(rows), frames, rows[0][3].shape[1]), np.float16)
    separators = np.zeros((len(rows), frames), dtype=bool)
    lengths = []
    for i, (_, _, _, features, boundaries) in enumerate(rows):
        batch[i, :len(features)] = features
        separators[i, boundaries] = True
        lengths.append(len(features))
    return (torch.as_tensor(batch, device=device, dtype=torch.float32),
            torch.as_tensor(separators, device=device), lengths)


def _logits(features, separators, roles, weights, bias, space):
    out = torch.bmm(features, weights[roles]) + bias[roles].unsqueeze(1)
    canonical = torch.full((out.shape[-1],), -15., device=out.device)
    canonical[space] = 15.
    return torch.where(separators.unsqueeze(-1), canonical, out)


def _batches(rows, size, rng=None):
    ordered = sorted(rows, key=lambda row: len(row[3]))
    batches = [ordered[i:i+size] for i in range(0, len(ordered), size)]
    if rng:
        rng.shuffle(batches)
    return batches


def _decode(sequence, chars):
    return "".join(chars[k-1] for i, k in enumerate(sequence) if k and (not i or k != sequence[i-1]))


def _report(rows, weights, bias, encoder, device):
    counts = Counter()
    per_role = {role: Counter() for role in ROLE_IDS}
    names = {i: name for name, i in ROLE_IDS.items()}
    with torch.inference_mode():
        for batch in _batches(rows, 128):
            x, breaks, lengths = _batch(batch, device)
            roles = torch.tensor([row[0] for row in batch], device=device)
            guesses = _logits(x, breaks, roles, weights, bias, encoder.space).argmax(-1).cpu().tolist()
            for row, seq, n in zip(batch, guesses, lengths, strict=True):
                raw = normalize(_decode(seq[:n], encoder.charset))
                name, target = names[row[0]], row[1]
                for c in (counts, per_role[name]):
                    c["examples"] += 1
                    c["multiline_examples"] += bool(row[4])
                    c["exact"] += raw == target
                    c["multiline_exact"] += bool(row[4]) and raw == target
                    c["space_insensitive_exact"] += raw.replace(" ", "") == target.replace(" ", "")
                    c["target_codepoints"] += len(target)
                    c["edits"] += Levenshtein.distance(raw, target)
    return {**counts, "fields": per_role}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--corpus", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--train-ac", type=int, default=4)
    cli.add_argument("--dev-ac", type=int, default=5)
    cli.add_argument("--test-ac", type=int, nargs="+", default=[17, 55])
    cli.add_argument("--train-rolls", type=int, default=20)
    cli.add_argument("--eval-rolls", type=int, default=6)
    cli.add_argument("--boxes-per-roll", type=int, default=280)
    cli.add_argument("--epochs", type=int, default=8)
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    cli.add_argument("--replay", type=Path, help="reuse exact roll stems and source checksums from an evaluation report")
    args = cli.parse_args()
    cohorts = [args.train_ac, args.dev_ac, *args.test_ac]
    if len(set(cohorts)) != len(cohorts) or args.out.exists():
        cli.error("Use disjoint constituencies and a new output directory")
    if min(args.train_rolls, args.eval_rolls, args.boxes_per_roll, args.epochs) < 1:
        cli.error("Use positive sample sizes and epoch count")
    if args.device == "cuda" and not torch.cuda.is_available():
        cli.error("CUDA is unavailable")
    replay = json.loads(args.replay.read_text()) if args.replay else None
    if replay and ([replay["train_ac"], replay["dev_ac"], *replay["test_ac"]] != cohorts
                   or replay["boxes_per_roll"] != args.boxes_per_roll):
        cli.error("Replay requires the same constituency cohorts and boxes per roll")
    layout = load_profile()
    backbone = resolve_visual_model(ENGLISH_READER)
    with (backbone / "crnn.onnx").open("rb") as stream:
        backbone_hash = file_digest(stream, "sha256").hexdigest()
    configuration = {
        "backbone_weights_sha256": backbone_hash,
        "layout_profile": layout["id"],
        "layout_profile_version": layout["version"],
        "epoch_count": args.epochs,
    }
    if replay:
        for key, value in configuration.items():
            if key in replay and replay[key] != value:
                cli.error(f"Replay configuration differs for {key}")
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.manual_seed(20261126)
    rng = Random(20261126)
    encoder = FrozenEncoder(backbone)
    sets = {}
    fingerprints = {}
    started = time.perf_counter()
    for ac in cohorts:
        if replay:
            expected = replay["source_checksums"][str(ac)]
            rolls = [(args.corpus / "pdfs" / f"{stem}.pdf",
                      args.corpus / "aligned" / stem / "examples.jsonl") for stem in expected]
        else:
            rolls = _rolls(args.corpus, ac, args.train_rolls if ac == args.train_ac else args.eval_rolls)
        sets[ac], fingerprints[ac] = _load(encoder, rolls, args.boxes_per_roll)
        if replay and fingerprints[ac] != expected:
            cli.error(f"Source or label checksum changed for AC {ac}")
        if not sets[ac]:
            cli.error(f"No aligned training examples for AC {ac}")
        print(f"AC {ac}: {len(sets[ac]):,} fields, {sum(bool(r[4]) for r in sets[ac]):,} multiline", flush=True)
    device = args.device
    base_w = torch.tensor(encoder.weights, device=device).repeat(len(ROLE_IDS)+1, 1, 1)
    base_b = torch.tensor(encoder.bias, device=device).repeat(len(ROLE_IDS)+1, 1)
    weights = torch.nn.Parameter(base_w.clone())
    bias = torch.nn.Parameter(base_b.clone())
    optimizer = torch.optim.AdamW([weights, bias], lr=0.001, weight_decay=0)
    criterion = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    history = []
    best = None
    best_score = (-1, float("-inf"))
    for epoch in range(1, args.epochs+1):
        losses = []
        for batch in _batches(sets[args.train_ac], 128, rng):
            x, breaks, lengths = _batch(batch, device)
            roles = torch.tensor([row[0] for row in batch], device=device)
            labels = torch.tensor([value for row in batch for value in row[2]], device=device)
            truth_lengths = [len(row[2]) for row in batch]
            prediction = _logits(x, breaks, roles, weights, bias, encoder.space).log_softmax(-1).transpose(0, 1)
            loss = criterion(prediction, labels, lengths, truth_lengths)
            loss = loss + 0.2 * (weights-base_w).square().mean() + 0.01 * (bias-base_b).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([weights, bias], 5)
            optimizer.step()
            losses.append(float(loss.detach()))
        dev = _report(sets[args.dev_ac], weights, bias, encoder, device)
        score = (dev["exact"], -dev["edits"])
        if score > best_score:
            best_score = score
            best = (weights.detach().clone(), bias.detach().clone(), epoch)
        history.append({"epoch": epoch, "loss": sum(losses)/len(losses), "dev_exact": dev["exact"], "dev_edits": dev["edits"]})
        print(f"Epoch {epoch}: dev exact {dev['exact']}/{dev['examples']}, edits {dev['edits']}", flush=True)

    final_w, final_b, epoch = best
    report = {
        **configuration,
        "training": "frozen visual encoder, role-conditioned projections with supervised CTC",
        "label_source": "provisional_diu_csv", "backbone": ENGLISH_READER,
        "epochs": history, "selected_epoch": epoch, "train_ac": args.train_ac,
        "dev_ac": args.dev_ac, "test_ac": args.test_ac, "source_checksums": fingerprints,
        "examples_per_ac": {ac: len(rows) for ac, rows in sets.items()},
        "boxes_per_roll": args.boxes_per_roll, "training_seconds": time.perf_counter()-started,
        "device": args.device, "torch": torch.__version__, "onnxruntime": ort.__version__,
        "evaluation": {ac: {"base": _report(sets[ac], base_w, base_b, encoder, device),
                            "adapted": _report(sets[ac], final_w, final_b, encoder, device)}
                       for ac in (args.dev_ac, *args.test_ac)},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as staging:
        pack = Path(staging) / "model"
        pack.mkdir()
        encoder.export(pack, final_w.cpu().numpy(), final_b.cpu().numpy())
        with (pack/"crnn.onnx").open("rb") as stream:
            report["weights_sha256"] = file_digest(stream, "sha256").hexdigest()
        report["weights_bytes"] = (pack/"crnn.onnx").stat().st_size
        (pack/"evaluation.json").write_text(json.dumps(report, indent=2) + "\n")
        pack.rename(args.out)
    print(f"Exported {args.out} with {report['weights_bytes']:,} bytes of weights", flush=True)


if __name__ == "__main__":
    main()
