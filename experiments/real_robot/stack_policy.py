"""Export and load a candidate bound to an exact 7D Tree, grip fit and task."""
from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re

from .data import MODEL_CONTRACT, sha256_file
from .protocol import PROPRIO_DIM, SCHEMA_VERSION, TASKS


STAGE = "stack_candidate_7d_v1"
SOURCES = {"L8-right7": 8, "L16-right7": 16}
_DIGEST = re.compile(r"[a-f0-9]{64}")


def descriptor(name, task, parent, split, grip):
    return dict(candidate=name, task=task, contract=STAGE, schema_version=SCHEMA_VERSION,
                proprio_dim=PROPRIO_DIM, model_schema=MODEL_CONTRACT["schema"], timing="projected",
                tree_weights_sha256=parent, split_sha256=split, source_head_sha256=grip, depth=SOURCES[name])


def check_descriptor(provenance, *, task, name, checkpoint):
    if task not in TASKS or name not in SOURCES or not isinstance(provenance, dict):
        raise ValueError("Unknown 7D candidate")
    if not isinstance(checkpoint, str) or not _DIGEST.fullmatch(checkpoint):
        raise ValueError("Expected a pinned 7D candidate checkpoint hash")
    keys = ("tree_weights_sha256", "split_sha256", "source_head_sha256")
    values = [provenance.get(key) for key in keys]
    if any(not isinstance(v, str) or not _DIGEST.fullmatch(v) for v in values):
        raise ValueError("Invalid candidate source digest")
    expected = descriptor(name, task, *values)
    if (any(provenance.get(k) != v for k, v in expected.items())
            or provenance.get("candidate_sha256") != checkpoint or provenance.get("observe_only")):
        raise ValueError("7D candidate metadata mismatch")
    return expected["depth"]


def export(name, fit, tree, out):
    from safetensors.torch import save
    from .grip_refit import restore
    from .policy import check_model_contract

    meta = json.loads((fit / "fit.json").read_text())
    report = json.loads((tree / "joint.json").read_text())
    check_model_contract(report)
    lineage = (report["task"], report["split_sha256"], report["weights_sha256"])
    task, split, parent = lineage
    if (meta["task"], meta["split"], meta["parent"]) != lineage or not meta["reload_verified"]:
        raise ValueError("Grip fit does not match the adapted Tree")
    if (report.get("tree_run_role") != "full_training" or report.get("reload_verified") is not True
            or report.get("stage") != "joint" or SOURCES[name] not in report.get("depths", [])
            or sha256_file(tree / "tree_joint.pt") != parent):
        raise ValueError("Invalid selected Tree or exit for candidate export")
    head = restore(fit / "best.pt", meta["best"], parent, SOURCES[name], "cpu", task=task, split=split)
    spec = descriptor(name, task, parent, split, meta["best"])
    payload = save(head.state_dict(), metadata={"contract": json.dumps(spec, sort_keys=True)})
    with out.open("xb") as stream:
        stream.write(payload)
    identity = dict(spec, candidate_sha256=sha256(payload).hexdigest())
    print(json.dumps(identity))


def install_candidate(policy, name, artifact, checkpoint):
    import torch
    from safetensors.torch import load
    from .grip_refit import GripHead
    from .grip_refit_cache import attach_features, pool
    from .policy import check_model_contract

    check_model_contract(policy.bar_config)
    payload = artifact.read_bytes()
    if sha256(payload).hexdigest() != checkpoint:
        raise ValueError("Candidate digest mismatch")
    buf = BytesIO(payload)
    header_size = int.from_bytes(buf.read(8), "little")
    if not 1 <= header_size <= len(payload) - 8:
        raise ValueError("Invalid candidate tensor header")
    spec = json.loads(json.loads(buf.read(header_size))["__metadata__"]["contract"])
    task = policy.bar_config["task"]
    depth = check_descriptor(dict(spec, candidate_sha256=checkpoint), task=task, name=name,
                             checkpoint=checkpoint)
    if (policy.manifest.get("observe_only") or policy.mode != "tree" or policy.depth != depth
            or policy.manifest.get("stage") != "joint" or policy.digest != spec["tree_weights_sha256"]
            or policy.bar_config["split_sha256"] != spec["split_sha256"]):
        raise ValueError("Wrong Tree for this 7D candidate")
    head = GripHead()
    head.load_state_dict(load(payload), strict=True)
    if any(not torch.isfinite(x).all() for x in head.state_dict().values()) or (head.scale <= 0).any():
        raise ValueError("Invalid head parameters")
    head.eval().requires_grad_(False).to(policy.device)
    tree = policy.model.requires_grad_(False)
    features, handles = attach_features(tree, [depth])

    def replace_grip(layer, inputs, output):
        with torch.no_grad(), torch.autocast(device_type=policy.device.type, enabled=False):
            x = pool(features.pop(depth), inputs[2])
            return dict(output, grip_logit=head(x, output["grip_logit"]))

    handles.append(getattr(tree, f"readout{depth}").register_forward_hook(replace_grip))
    policy.manifest.update(spec, candidate_sha256=checkpoint)
    policy.digest = checkpoint
    return handles


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=SOURCES)
    parser.add_argument("fit", type=Path)
    parser.add_argument("tree", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    export(args.model, args.fit, args.tree, args.out)
