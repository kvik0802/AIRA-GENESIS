"""Experiment tracking: one directory per experiment, configs and artifacts."""
from __future__ import annotations

import time
from pathlib import Path

from ..utils.io import ensure_dir, load_json, save_json


class ExperimentTracker:
    def __init__(self, root: str | Path, name: str, config: dict | None = None):
        self.id = f"{name}-{time.strftime('%Y%m%d-%H%M%S')}"
        self.dir = ensure_dir(Path(root) / self.id)
        self.config = config or {}
        if self.config:
            save_json(self.config, self.dir / "config.json")

    def record(self, key: str, payload: dict) -> Path:
        return save_json(payload, self.dir / f"{key}.json")

    def artifact_path(self, name: str) -> Path:
        return self.dir / name

    def summary(self) -> dict:
        files = sorted(p.name for p in self.dir.iterdir() if p.is_file())
        return {"experiment_id": self.id, "directory": str(self.dir), "artifacts": files}

    @staticmethod
    def load_config(experiment_dir: str | Path) -> dict:
        return load_json(Path(experiment_dir) / "config.json")
