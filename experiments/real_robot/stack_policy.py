"""Pinned single-exit Stack Cans candidates. Hardware approval is local to the rig."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

PARENT = "c1239477fd2d9b01c53f30c8856d63fcd553dad07d24c2893398a2f7909a58dd"
SPLIT = "1e0be60b731e34262f631cd4d24bc95d2b022c7c36d53294f002991e89cbbe67"
SOURCES = {
    "L8-v1": (8, "e0136a7a62e230c1883be2972b31fb0531baa1955ddd4abe3f7cbda150bda83c"),
    "L16-v4": (16, "f4e512d9124eb7c59f8f79ce8b110fb2ff0f77f00140ee38405a98c3911b7f2c"),
}
STAGE = "stack_candidate_v1"
ARTIFACTS = {
    "L8-v1": "3c13ece410b78cb61ffa5c8f3af717ec45a619d85ed8473c62e00f8ea474bef8",
    "L16-v4": "227af83041268ba831fffa2bb605f75da8fa107fa8eb52dced103bba425c2ef5",
}


def descriptor(name):
    depth, digest = SOURCES[name]
    return dict(task="stack_cans", candidate=name, contract=STAGE, tree_weights_sha256=PARENT,
                split_sha256=SPLIT, source_head_sha256=digest, depth=depth, timing="projected")


def export(name, fit, out):
    """Export one pinned head, with its own format and independent identity."""
    from safetensors.torch import save
    from .grip_refit import restore
    depth, digest = SOURCES[name]
    meta = json.loads((fit / "fit.json").read_text())
    if (meta["best"], meta["parent"], meta["split"], meta["reload_verified"]) != (digest, PARENT, SPLIT, True):
        raise ValueError("Unexpected source run")
    head = restore(fit / "best.pt", digest, PARENT, depth, "cpu")
    payload = save(head.state_dict(), metadata={"contract": json.dumps(descriptor(name), sort_keys=True)})
    with out.open("xb") as stream:
        stream.write(payload)
    print(json.dumps(dict(descriptor(name), checkpoint=sha256(payload).hexdigest())))


def install_candidate(policy, name, artifact, checkpoint):
    import torch
    from safetensors import safe_open
    from .grip_refit import GripHead
    from .grip_refit_cache import attach_features, pool

    expected = descriptor(name)
    depth = expected["depth"]
    if (policy.manifest.get("observe_only") or policy.mode != "tree" or policy.depth != depth
            or policy.manifest.get("stage") != "joint" or policy.digest != PARENT
            or policy.bar_config["task"] != "stack_cans" or policy.bar_config["split_sha256"] != SPLIT):
        raise ValueError("Wrong Tree for the Stack Cans candidate")
    if checkpoint != ARTIFACTS[name] or sha256(artifact.read_bytes()).hexdigest() != checkpoint:
        raise ValueError("Candidate digest mismatch")
    direct = name == "L16-v4"
    head = GripHead(transition=direct, direct=direct)
    with safe_open(artifact, framework="pt", device="cpu") as store:
        if json.loads(store.metadata()["contract"]) != expected:
            raise ValueError("Candidate metadata mismatch")
        head.load_state_dict({k: store.get_tensor(k) for k in store.keys()}, strict=True)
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
    policy.manifest.update(expected, candidate_sha256=checkpoint)
    policy.digest = checkpoint
    return handles


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=SOURCES)
    parser.add_argument("fit", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    export(args.model, args.fit, args.out)
