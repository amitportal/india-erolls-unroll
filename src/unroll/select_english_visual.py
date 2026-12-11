"""Choose each English CTC projection on the development constituency."""

import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import onnx
from onnx import numpy_helper


def _sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def select(source, destination):
    if destination.exists():
        raise ValueError("Use a new output directory")
    report = json.loads((source / "evaluation.json").read_text(encoding="utf-8"))
    weights_path = source / "crnn.onnx"
    if _sha256(weights_path) != report["weights_sha256"]:
        raise ValueError("The model checksum differs from the training report")
    roles = json.loads((source / "roles.json").read_text(encoding="utf-8"))
    dev = report["evaluation"][str(report["dev_ac"])]
    selected = {
        role: max(("base", "adapted"), key=lambda key: (
            dev[key]["fields"][role]["exact"], -dev[key]["fields"][role]["edits"],
        )) for role in roles
    }
    model = onnx.load(weights_path)
    retained = []
    for param in model.graph.initializer:
        if param.name in {"fc.bias", "onnx::MatMul_495"}:
            # These initializers belong to the removed base output head.
            continue
        if param.name in {"field_ctc_weights", "field_ctc_bias"}:
            data = numpy_helper.to_array(param).copy()
            for role, role_id in roles.items():
                if selected[role] == "base":
                    data[role_id] = data[0]
            param = numpy_helper.from_array(data, param.name)
        retained.append(param)
    model.graph.ClearField("initializer")
    model.graph.initializer.extend(retained)
    onnx.checker.check_model(model)

    for entry in report["evaluation"].values():
        fields = {role: entry[selection]["fields"][role] for role, selection in selected.items()}
        totals = Counter()
        for counts in fields.values():
            totals.update(counts)
        entry["selected"] = {**totals, "fields": fields}
    report["role_selection"] = selected
    report["training_model_sha256"] = report["weights_sha256"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        pack = Path(temporary) / "model"
        pack.mkdir()
        for name in ("arch.json", "charset.json", "roles.json"):
            shutil.copyfile(source / name, pack / name)
        path = pack / "crnn.onnx"
        onnx.save(model, path)
        report["weights_sha256"] = _sha256(path)
        report["weights_bytes"] = path.stat().st_size
        (pack / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        pack.rename(destination)
    return selected


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    roles = select(args.model, args.out)
    print(json.dumps(roles))


if __name__ == "__main__":
    main()
