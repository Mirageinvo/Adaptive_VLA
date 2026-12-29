#!/usr/bin/env python3
"""Stage A item 4: chunk replay, goal switch and reset mid-chunk on a stand-in environment.

Uses the real BarCalvinPolicy.step/reset (the K-series adapter inherits them) and the real
calvin_eval.rollout_subtask; only _predict_chunk, the environment and the task oracle are stand-ins.
Each predicted chunk is tagged (call index in channel 0, position in channel 1), so every executed
command can be traced back to the observation and instruction it was predicted for.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calvin_common as cc  # noqa: E402
import calvin_eval as ce  # noqa: E402


def main():
    sr_eval, _ = cc.load_eval_modules()
    T, N = sr_eval.CHUNK_LEN, sr_eval.EXEC_HORIZON

    class TaggedPolicy(sr_eval.BarCalvinPolicy):
        def __init__(self):
            super().__init__(None, None, None, None, None)
            self.calls = []

        def _predict_chunk(self, obs):
            k = len(self.calls)
            self.calls.append(dict(obs_step=int(obs["step"]), lang=self.lang))
            c = np.zeros((T, 7), np.float32)
            c[:, 0] = k / 1000.0
            c[:, 1] = np.arange(T) / 1000.0
            c[:, 6] = 1.0
            return c

    class StandInEnv:
        def __init__(self):
            self.t = 0
            self.actions = []

        def get_obs(self):
            return {"step": self.t}

        def get_info(self):
            return {"t": self.t}

        def step(self, a):
            self.actions.append(np.asarray(a))
            self.t += 1
            return self.get_obs(), 0.0, False, {"t": self.t}

    class Oracle:
        def __init__(self, succeed_at):
            self.succeed_at = succeed_at

        def get_task_info_for_set(self, start, cur, subtasks):
            return set(subtasks) if cur["t"] - start["t"] >= self.succeed_at else set()

    def tag(a):
        return int(round(a[0] * 1000)), int(round(a[1] * 1000))

    res = {}
    # 1) replay: 30 steps without success -> calls at env steps 0, 12, 24; positions 0..11 each, no repeats
    env, pol = StandInEnv(), TaggedPolicy()
    ok, steps = ce.rollout_subtask(env, pol, Oracle(10 ** 9), "t", "goal A", 30)
    tags = [tag(a) for a in env.actions]
    want = [(k, i) for k in range(3) for i in range(N)][:30]
    res["replay"] = dict(passed=tags == want and [c["obs_step"] for c in pol.calls] == [0, 12, 24]
                         and not ok and steps == 30, calls=pol.calls, first_tags=tags[:14])

    # 2) goal switch inside an unfinished chunk: subtask 1 succeeds after 5 steps (7 commands left in
    # the buffer); subtask 2 must start with a fresh prediction for the new instruction at the current state
    env, pol = StandInEnv(), TaggedPolicy()
    ok1, s1 = ce.rollout_subtask(env, pol, Oracle(5), "t1", "goal A", 360)
    ok2, s2 = ce.rollout_subtask(env, pol, Oracle(3), "t2", "goal B", 360)
    tags = [tag(a) for a in env.actions]
    res["goal_switch"] = dict(
        passed=ok1 and s1 == 5 and ok2 and s2 == 3 and tags[:5] == [(0, i) for i in range(5)]
        and tags[5:8] == [(1, i) for i in range(3)] and pol.calls[1] == dict(obs_step=5, lang="goal B"),
        calls=pol.calls, tags=tags)

    # 3) reset mid-chunk: after 4 executed commands reset() drops the remaining 8; the next step
    # predicts again on the current observation, from position 0
    env, pol = StandInEnv(), TaggedPolicy()
    for _ in range(4):
        env.step(pol.step(env.get_obs(), "goal A"))
    buffered = len(pol._buf)
    pol.reset()
    env.step(pol.step(env.get_obs(), "goal A"))
    tags = [tag(a) for a in env.actions]
    res["reset_mid_chunk"] = dict(passed=buffered == N - 4 and tags[4] == (1, 0) and
                                  pol.calls[1]["obs_step"] == 4, buffered_before_reset=buffered, tags=tags)

    res["contract"] = dict(T=T, N=N, adapter="sr_eval.BarCalvinPolicy (inherited by calvin_k_policy)",
                           rollout="calvin_eval.rollout_subtask")
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("adapter_test.json")
    out.write_text(json.dumps(res, indent=1, default=str))
    for k in ("replay", "goal_switch", "reset_mid_chunk"):
        print(f"{k}: {'passed' if res[k]['passed'] else 'FAILED'}")
    return 0 if all(res[k]["passed"] for k in ("replay", "goal_switch", "reset_mid_chunk")) else 3


if __name__ == "__main__":
    sys.exit(main())
