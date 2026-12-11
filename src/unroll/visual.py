"""Direct visual reading of the variable text in roll field crops."""

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from ._primitives import crnn_batch, trim
from .model_hub import default_cache_dir, resolve_visual_model

MODEL_ROOT = default_cache_dir()
ENGLISH_READER = "unroll_eng_base_v1"
ENGLISH_ALTERNATE = "unroll_eng_cover_v1"


class VisualReader:
    """Read a batch of roll value crops with one ONNX model on CPU."""

    def __init__(self, model_dir):
        resolved = resolve_visual_model(model_dir)
        with (resolved / "charset.json").open(encoding="utf-8") as stream:
            self.charset = json.load(stream)
        architecture = resolved / "arch.json"
        self.stretch = float(json.loads(architecture.read_text()).get("xs", 1.0)) if architecture.is_file() else 1.0
        self.trim_frames = not (resolved / "notrim").exists()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.enable_cpu_mem_arena = False
        self.weights = resolved / "crnn.onnx"
        self.name = resolved.name
        self.session = ort.InferenceSession(str(self.weights), sess_options=options, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.decode = crnn_batch
        roles = resolved / "roles.json"
        self.role_ids = json.loads(roles.read_text(encoding="utf-8")) if roles.is_file() else {}
        inputs = {item.name for item in self.session.get_inputs()}
        if ("field_role" in inputs) != bool(self.role_ids):
            raise ValueError("Visual model and field-role mapping do not match")

    def read(self, images, keep_probabilities=False, *, roles=None):
        if roles is not None and len(roles) != len(images):
            raise ValueError("Supply one field role per crop")
        order = sorted(range(len(images)), key=lambda index: images[index].shape[1] / images[index].shape[0])
        result = [None] * len(images)
        for start in range(0, len(order), 64):
            indices = order[start:start + 64]
            extra = None
            if self.role_ids:
                codes = [self.role_ids.get(roles[i], 0) for i in indices] if roles is not None else [0] * len(indices)
                extra = {"field_role": np.asarray(codes, np.int64)}
            guesses = self.decode(
                self.session, self.input_name, self.charset, [images[i] for i in indices],
                self.stretch, self.trim_frames, keep_p=keep_probabilities, extra_inputs=extra,
            )
            for index, reading in zip(indices, guesses, strict=True):
                result[index] = reading
        return result


def crop_value(image, bbox, inset=0):
    """Cut a normalized field region and remove empty margins."""
    height, width = image.shape
    left, top, right, bottom = (
        round(value * size) for value, size in zip(bbox, (width, height, width, height), strict=True)
    )
    crop = image[max(0, top):min(height, bottom), max(0, left):min(width, right)]
    if inset and min(crop.shape) > 2 * inset:
        crop = crop[inset:-inset, inset:-inset]
    return trim(crop, margin=2, dark=170) if crop.size else None
