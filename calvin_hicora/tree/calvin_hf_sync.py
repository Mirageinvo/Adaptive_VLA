#!/usr/bin/env python3
"""Mirror SFT progress to the private HF repo so a run can resume on another machine.

Every --every seconds: small files (progress.json, curve.json, train.json, logs) of every run;
resume.pt when its update counter crossed a new multiple of --resume-every (warmup end included)
or the run finished; best.pt when the run finished. After any large upload the repo history is
squashed so superseded checkpoints are not kept.
"""
import argparse
import json
import os
import time

from huggingface_hub import HfApi

REPO = "hackhackhack66666/calvin-tree-rl"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="/tmp/labuser/calvin_sft")
    p.add_argument("--logs", default="/datasets/labuser/eval10k/calvin_tree/sft/logs")
    p.add_argument("--checks", default="/datasets/labuser/eval10k/calvin_tree/sft/checks")
    p.add_argument("--every", type=int, default=1200)
    p.add_argument("--resume-every", type=int, default=1000)
    a = p.parse_args()
    api = HfApi()
    state_path = os.path.join(a.out, ".hf_sync.json")
    state = json.load(open(state_path)) if os.path.exists(state_path) else {}
    while True:
        big = False
        try:
            if os.path.isdir(a.checks):
                api.upload_folder(folder_path=a.checks, path_in_repo="train/checks", repo_id=REPO,
                                  allow_patterns=["*.json"], commit_message="SFT checks")
            if os.path.isdir(a.logs):
                api.upload_folder(folder_path=a.logs, path_in_repo="train/logs", repo_id=REPO,
                                  commit_message="SFT logs")
            for run in sorted(os.listdir(a.out)) if os.path.isdir(a.out) else []:
                d = os.path.join(a.out, run)
                if not os.path.isdir(d) or run.startswith(("fitcheck", ".")):
                    continue
                api.upload_folder(folder_path=d, path_in_repo=f"train/{run}", repo_id=REPO,
                                  allow_patterns=["progress.json", "curve.json", "train.json"],
                                  commit_message=f"{run} progress")
                pr = os.path.join(d, "progress.json")
                if not os.path.exists(pr):
                    continue
                prog = json.load(open(pr))
                done = os.path.exists(os.path.join(d, "train.json"))
                mark = f"{prog['phase']}:{prog['u'] // a.resume_every}" + (":done" if done else "")
                st = state.setdefault(run, {})
                if mark != st.get("resume_mark") and os.path.exists(os.path.join(d, "resume.pt")):
                    api.upload_file(path_or_fileobj=os.path.join(d, "resume.pt"),
                                    path_in_repo=f"train/{run}/resume.pt", repo_id=REPO,
                                    commit_message=f"{run} resume.pt at {prog['phase']} {prog['u']}")
                    st["resume_mark"], big = mark, True
                    print(f"[hf] {run}: resume.pt at {prog['phase']} {prog['u']}", flush=True)
                if done and not st.get("best_done"):
                    api.upload_file(path_or_fileobj=os.path.join(d, "best.pt"),
                                    path_in_repo=f"train/{run}/best.pt", repo_id=REPO,
                                    commit_message=f"{run} best.pt")
                    st["best_done"], big = True, True
                    print(f"[hf] {run}: best.pt", flush=True)
                json.dump(state, open(state_path, "w"))
            if big:
                api.super_squash_history(repo_id=REPO)
                print("[hf] history squashed", flush=True)
        except Exception as e:  # network or hub hiccup: retry next round
            print(f"[hf] {time.strftime('%H:%M:%S')} error: {e!r}", flush=True)
        time.sleep(a.every)


if __name__ == "__main__":
    main()
