"""Replay a finished training run's metrics into Weights & Biases (W&B).

A training run of :class:`stargazer.environment.TrainingRun` writes one line of metrics
for each step to ``metrics.jsonl`` in its log directory, and its settings to
``record.json``. A run started with ``--wandb-project`` also sends the metrics to W&B
as it writes them. This module sends the metrics of a run that did not, so that every
run on file shows as graphs in one W&B project. It reads the files only; it does not
contact Tinker.

A step is one update of the policy (the model being trained) on one batch of episode
groups. An episode is one light curve with a hidden answer, the truth; the metrics
hold the reward and the outcome counts of the episodes of each step.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class MetricsReplay:
    """The metrics and the record of one finished training run, ready to send to W&B.

    Parameters
    ----------
    name : str
        The run's name: the log directory's name, or the prefix of its copy under
        ``results/train/``.
    metrics : list of dict
        One dict for each line of ``metrics.jsonl``, each with a ``step`` key.
    record : dict
        The run's ``record.json``. Empty for a run of the cookbook's own config,
        which wrote none.
    """

    def __init__(self, name: str, metrics: list[dict], record: dict[str, Any]):
        self.name = name
        self.metrics = metrics
        self.record = record

    @property
    def n_steps(self) -> int:
        """The number of metric lines, one for each step."""
        return len(self.metrics)

    @classmethod
    def from_path(cls, path: Path) -> MetricsReplay:
        """Read a run from its log directory or from its copy under ``results/train/``.

        Parameters
        ----------
        path : Path
            A log directory that holds ``metrics.jsonl`` and ``record.json``, or a
            prefix such as ``results/train/rl1_inkling_small_s98_v3`` whose files are
            ``<prefix>_metrics.jsonl`` and ``<prefix>_record.json``.

        Raises
        ------
        FileNotFoundError
            If no metrics file is at the path.
        """
        if path.is_dir():
            metrics_path, record_path = path / "metrics.jsonl", path / "record.json"
        else:
            metrics_path = path.with_name(f"{path.name}_metrics.jsonl")
            record_path = path.with_name(f"{path.name}_record.json")
        if not metrics_path.exists():
            raise FileNotFoundError(f"no metrics file at {metrics_path}")
        metrics = [json.loads(line) for line in metrics_path.read_text().splitlines() if line.strip()]
        record = json.loads(record_path.read_text()) if record_path.exists() else {}
        return cls(path.name, metrics, record)

    def send(self, project: str, run_name: str | None = None) -> str:
        """Log every step to a new W&B run and return the run's address.

        Parameters
        ----------
        project : str
            The W&B project.
        run_name : str or None
            The W&B run name. None uses :attr:`name`.

        Notes
        -----
        The record goes to the run's config and the run carries the tag ``replay``, so
        a reader can tell a replayed run from a live one. Each metric line goes in at
        its own ``step``, so the curves of a replayed run and of a live run share one
        x axis. The key is ``WANDB_API_KEY`` in the environment.
        """
        import wandb

        run = wandb.init(project=project, name=run_name or self.name, config=self.record, tags=["replay"])
        for line in self.metrics:
            values = {key: value for key, value in line.items() if key != "step"}
            run.log(values, step=int(line["step"]))
        run.finish()
        return run.url
