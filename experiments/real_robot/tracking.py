"""Scalar training curves with local JSONL and optional Weights & Biases."""

import json
from pathlib import Path
import sys
from tempfile import mkdtemp


class TrainingCurves:
    def __init__(self, output, model, task, seed, *, config_path=None):
        self.output = Path(output)
        self.kind = model
        self.task = task
        self.seed = seed
        self.config_path = config_path or self.output.parent / "wandb.json"
        self.run = None

    def __enter__(self):
        config = json.loads(self.config_path.read_text()) if self.config_path.is_file() else {}
        mode = config.get("mode", "disabled")
        self.every = int(config.get("log_every", 10))
        if mode not in {"disabled", "offline", "online"} or self.every < 1:
            raise ValueError("Set W&B mode to disabled, offline or online and log_every to a positive value")
        directory = self.output.parent / "curves"
        directory.mkdir(parents=True, exist_ok=True)
        self.directory = Path(mkdtemp(prefix=f"{self.output.name}-", dir=directory))
        print(f"Training curves: {self.directory}", flush=True)
        if mode != "disabled":
            try:
                import wandb
                self.run = self._wandb_run(wandb, config, mode)
            except (ImportError, OSError, RuntimeError) as error:
                print(f"W&B unavailable. Writing scalar curves to JSONL ({type(error).__name__}).",
                      file=sys.stderr, flush=True)
            else:
                if self.run is not None:
                    print(f"W&B mode={self.run.settings.mode} directory={self.run.dir}", flush=True)
        return self

    def _wandb_run(self, wandb, config, mode):
        settings = wandb.Settings(console="off", disable_git=True, disable_code=True,
                                  x_disable_meta=True, x_disable_stats=True, init_timeout=20)
        args = dict(project=config.get("project", "adaptive-vla-cobot-magic"), entity=config.get("entity"),
                    group=config.get("group"), job_type=self.kind, dir=str(self.directory),
                    name=f"{self.task}-{self.kind}-s{self.seed}", save_code=False, settings=settings,
                    config=dict(task=self.task, model=self.kind, seed=self.seed))
        try:
            return wandb.init(mode=mode, **args)
        except wandb.errors.Error:
            if mode == "online":
                try:
                    return wandb.init(mode="offline", **args)
                except wandb.errors.Error:
                    pass
            print("W&B initialization failed. Writing scalar curves to JSONL.", file=sys.stderr, flush=True)
            return None

    def log(self, step, metrics):
        with (self.directory / "metrics.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"step": step, **metrics}, allow_nan=False) + "\n")
        if self.run is not None:
            try:
                self.run.log(metrics, step=step)
            except Exception as error:
                print(f"W&B logging stopped ({type(error).__name__}). JSONL logging continues.",
                      file=sys.stderr, flush=True)
                self.failed_run, self.run = self.run, None

    def __exit__(self, *_):
        run = self.run or getattr(self, "failed_run", None)
        if run is not None:
            try:
                run.finish()
            except Exception as error:
                print(f"W&B finalization failed ({type(error).__name__}).", file=sys.stderr, flush=True)
