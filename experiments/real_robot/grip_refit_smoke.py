"""Exercise joint L8 plus the observe-only head on recorded transitions over loopback V3."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import secrets
from time import monotonic_ns

import grpc
import numpy as np
import piper_v3_pb2_grpc as rpc

from .data import Windows, observation_stamps_ns, sha256_file, write_new_json
from .grip_refit import install_observer
from .observe import Observation, validate_plan
from .offline import ReplayPolicy
from .piper_robot import check_policy_info
from .piper_rpc import OPTIONS, PolicyClient, PolicyService


def smoke(args):
    split = json.loads(args.split.read_text())
    fit = json.loads((args.fit / "fit.json").read_text())
    args.policy, args.stage, args.depth, args.device = "tree", "joint", 8, "cuda:0"
    args.task, args.checkpoint, args.execute = split["task"], fit["best"], False
    bank = Windows(args.root, split, "dev")
    model = ReplayPolicy(args, split)
    if (model.digest != fit["parent"] or split["task"] != fit["task"]
            or sha256_file(args.split) != fit["split"] or not fit["reload_verified"]):
        raise ValueError("Wrong fitted head for this 7D Tree and split")
    events = json.loads(args.events.read_text())
    if (events["split_sha256"], events["task"], events["partition"]) != (fit["split"], fit["task"], "dev"):
        raise ValueError("Expected reviewed grip events from dev only")
    samples = []
    for i, e in enumerate(bank.episodes):
        for event in events["episodes"].get(e["sha256"], []):
            window_start = event["action_index"] // 8 * 8
            s = bank[bank.bounds[i] - e["rows"] + window_start]
            obs = Observation("recorded", len(samples)+1, args.task, monotonic_ns(), s["cameras"],
                              s["images"], s["state"], observation_stamps_ns(s["timestamps"]))
            samples.append((obs, model(obs).joints_rad))
    if not samples:
        raise ValueError("No reviewed dev observations for smoke verification")
    install_observer(model, args.fit / "best.pt", args.checkpoint)
    expected = [model(obs) for obs, _ in samples]
    token = secrets.token_urlsafe(32)
    server = grpc.server(ThreadPoolExecutor(max_workers=1), options=OPTIONS)
    service = PolicyService(model, token=token, task=args.task, policy="tree", stage="joint", depth=8)
    rpc.add_PolicyServicer_to_server(service, server)
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    client = PolicyClient(port, token)
    errors = []
    try:
        info = client.info(10)
        check_policy_info(info, args)
        for (obs, arm), direct in zip(samples, expected, strict=True):
            pred, _ = client.predict(obs, 30)
            validate_plan(obs, pred, args.checkpoint, "open_probability")
            np.testing.assert_array_equal(arm, pred.joints_rad)
            errors.append(float(np.max(np.abs(pred.open_probability - direct.open_probability))))
            np.testing.assert_allclose(pred.open_probability, direct.open_probability, atol=1e-5, rtol=0)
    finally:
        client.close()
        server.stop(0).wait()
    write_new_json(args.out, dict(checkpoint=args.checkpoint, stage=info.stage, grpc="loopback",
                                  recorded_samples=len(samples), max_probability_delta=max(errors),
                                  joints_exact=True, commands_published=0))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("base", "bar-run", "tree-run", "root", "split", "fit", "events", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    smoke(parser.parse_args())
