"""Check real Long training windows against live observation conventions."""
import numpy as np
import torch

from smolvla_policy import CAMERAS, IMAGES, prepare_observation
from smolvla_prepare import H, read, sources, write


def canonical_state(robot):
    """Independent xyzw -> rotation vector, in the simulator's sign convention."""
    pos = robot["eef"]["pos"]
    quat = np.asarray(robot["eef"]["quat"], dtype=np.float64)
    xyz, w = quat[:3], quat[3]
    radius = np.linalg.norm(xyz)
    angle = 2 * np.arctan2(radius, w)
    rotation = xyz * (angle / radius) if radius else np.zeros(3)
    return np.concatenate((pos, rotation, robot["gripper"]["qpos"]))


def camera_distances(recorded, live):
    # A scene-level sanity check. Object poses need not match across demonstrations.
    return [[float((x - view).abs().mean()) for y in live for view in (y, y.flip(-2, -1))]
            for x in recorded]


@torch.no_grad()
def check_inputs(args, suite, start, policy, folder):
    from PIL import Image
    from smolvla_eval import start_env
    from smolvla_train import Windows

    if sources(args.root) != read(args.prepared / "sources.json"):
        raise ValueError("Training input artifacts changed")
    split = read(args.prepared / "split.json")
    windows = Windows(args.root / "dataset", split)
    env, raw, hashes = start_env(suite, start)
    try:
        obs = prepare_observation(raw, start["language"])
        state = canonical_state(raw["robot_state"])
        np.testing.assert_allclose(obs["observation.state"][0].numpy(), state, atol=1e-4)
        live = [obs[k][0] for k in IMAGES]
        live_batch = policy.pre(obs)
        widths = []
        for grip in (1., -1.):
            command = np.zeros(7, np.float32)
            command[-1] = grip
            for _ in range(12):
                result, _, done, _ = env._env.step(command.copy())
                if done:
                    raise RuntimeError("Unexpected terminal during gripper check")
            widths.append(float(np.linalg.norm(result["robot0_gripper_qpos"])))
    finally:
        env.close()

    group = split["groups"][start["task_id"]]
    indices, panels, distances, states, actions = [], [live], [], [], []
    table = windows.data.hf_dataset.with_format("torch", columns=["observation.state", "action"])
    for ep in group["train"][:3] + group["valid"][:1]:
        lo, length = ep["start"], ep["length"]
        hi = lo + length
        columns = table[lo:hi]
        state_rows = torch.as_tensor(columns["observation.state"]).float()
        action_rows = torch.as_tensor(columns["action"]).float()
        states.append(state_rows)
        actions.append(action_rows)
        switches = torch.where(action_rows[1:, 6] * action_rows[:-1, 6] < 0)[0]
        times = {0, length // 2, max(0, length-H), length-1}
        if len(switches):
            times.add(int(switches[0]))
        for t in sorted(times):
            idx = lo + t
            frame = windows.data[idx]
            if (frame["task"].strip() != start["language"].strip() or int(frame["index"]) != idx
                    or int(frame["episode_index"]) != ep["episode"] or int(frame["frame_index"]) != t):
                raise ValueError(f"Wrong task or frame at {idx}")
            batch, targets, mask = windows.batch([idx], policy.pre, args.device)
            n = min(H, length-t)
            torch.testing.assert_close(mask[0].cpu(), torch.arange(H) < n)
            torch.testing.assert_close(targets[0, :n].cpu(), action_rows[t:t+n])
            torch.testing.assert_close(policy.post(batch["action"]).cpu(), targets.cpu(), atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(frame["observation.state"], state_rows[t])
            # Process the recorded state through the same input normalization as a live state.
            replay = policy.pre({**obs, "observation.state": state_rows[t:t+1], "task": [start["language"]]})
            torch.testing.assert_close(batch["observation.state"], replay["observation.state"])
            for src, dst in zip(IMAGES, CAMERAS):
                torch.testing.assert_close(batch[dst][0].cpu(), frame[src])
            for key in ("observation.language.tokens", "observation.language.attention_mask"):
                torch.testing.assert_close(batch[key], live_batch[key])
            if t == 0:
                views = [frame[k] for k in IMAGES]
                panels.append(views)
                distances.append(camera_distances(views, live))
            indices.append(dict(episode=ep["episode"], t=t, valid=n))

    errors = np.mean(distances, axis=0)
    action = torch.cat(actions)
    if not torch.isfinite(action).all() or action.abs().max() > 1.0001:
        raise ValueError("Invalid action range")
    # Compare finger separation after a sustained positive/negative action.
    widths_by_sign = []
    for sign in (1, -1):
        sample = []
        for s, a in zip(states, actions):
            sustained = (sign * a[:-1, 6]).unfold(0, 8, 1).amin(-1) > 0
            sample.extend(s[8:, 6:].norm(dim=-1)[sustained].tolist())
        if not sample:
            raise ValueError("Missing sustained gripper action")
        widths_by_sign.append(float(np.median(sample)))
    rows = [torch.cat(pair, -1).permute(1, 2, 0) for pair in panels]
    Image.fromarray((torch.cat(rows)*255).round().byte().numpy()).save(folder / "train_rollout.png")
    state0 = torch.stack([s[0] for s in states]).numpy()
    # Compare the reset pose with the start distribution, allowing equivalent ±pi rotations.
    from scipy.spatial.transform import Rotation
    angles = (Rotation.from_rotvec(state0[:, 3:6]).inv() * Rotation.from_rotvec(state[3:6])).magnitude()
    pose = dict(position_m=float(np.median(np.linalg.norm(state0[:, :3] - state[:3], axis=1))),
                rotation_rad=float(np.median(angles)),
                fingers_m=float(np.median(np.linalg.norm(state0[:, 6:] - state[6:], axis=1))))
    checks = dict(camera_order_and_rotation=errors.argmin(1).tolist() == [0, 2],
                  gripper_sign=(widths[0]-widths[1])*(widths_by_sign[0]-widths_by_sign[1]) > 0)
    audit = dict(checks=checks, reset_difference=pose, windows=indices, live_hashes=hashes, live_state=state.tolist(),
                 demo_initial_states=state0.tolist(), camera_mae=errors.tolist(),
                 live_grip_widths=widths, demo_grip_widths=widths_by_sign,
                 action_min=action.amin(0).tolist(), action_max=action.amax(0).tolist())
    write(folder / "train_rollout.json", audit)
    if not all(checks.values()):
        raise ValueError(f"Review train_rollout.png and train_rollout.json before training: {checks}")
