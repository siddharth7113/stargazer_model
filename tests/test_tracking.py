"""Unit tests for stargazer.tracking: reading a finished training run and replaying it into W&B.

A stub module stands in for ``wandb``, so no test contacts W&B. The stub records what the replay
sends: the run's project, name, config and tags, and each logged line with its step.
"""

import json
import sys
import types

import pytest

from stargazer.tracking import MetricsReplay


def _write_run(directory, metrics, record=None):
    """Write metrics.jsonl and, if given, record.json into a log directory."""
    directory.mkdir()
    (directory / "metrics.jsonl").write_text("".join(json.dumps(line) + "\n" for line in metrics))
    if record is not None:
        (directory / "record.json").write_text(json.dumps(record))
    return directory


class StubRun:
    """A stand-in for a W&B run that keeps every logged line."""

    url = "https://wandb.example/run"

    def __init__(self, **arguments):
        self.arguments = arguments
        self.logged = []
        self.finished = False

    def log(self, values, step):
        self.logged.append((step, values))

    def finish(self):
        self.finished = True


def test_metrics_replay_reads_a_log_directory_and_its_copy_under_results(tmp_path):
    """A run is read from its log directory and from the prefixed copies under results/train/, which is
    where the record of a finished run lives once the log directory is gone.
    """
    _write_run(tmp_path / "rl1", [{"step": 0, "reward": 0.5}], {"learning_rate": 5e-5})
    (tmp_path / "copy_metrics.jsonl").write_text(json.dumps({"step": 0, "reward": 0.5}) + "\n")
    (tmp_path / "copy_record.json").write_text(json.dumps({"learning_rate": 5e-5}))
    from_directory = MetricsReplay.from_path(tmp_path / "rl1")
    from_copy = MetricsReplay.from_path(tmp_path / "copy")
    assert from_directory.name == "rl1" and from_copy.name == "copy"
    assert from_directory.record == from_copy.record == {"learning_rate": 5e-5}
    assert from_directory.n_steps == from_copy.n_steps == 1


def test_metrics_replay_refuses_a_path_with_no_metrics(tmp_path):
    """A path with no metrics file fails at once, so a typing error never makes an empty W&B run."""
    with pytest.raises(FileNotFoundError, match="metrics"):
        MetricsReplay.from_path(tmp_path / "missing")


def test_metrics_replay_logs_each_line_at_its_own_step_with_the_record_and_the_replay_tag(
    tmp_path, monkeypatch
):
    """Each line goes in at its step without the step key, the record becomes the run's config and the
    run is tagged replay, so a replayed curve lines up with a live one and a reader can tell them apart.
    """
    runs = []
    stub = types.ModuleType("wandb")
    stub.init = lambda **arguments: runs.append(StubRun(**arguments)) or runs[-1]
    monkeypatch.setitem(sys.modules, "wandb", stub)
    metrics = [{"step": 0, "reward": 0.5}, {"step": 10, "reward": 0.6, "test/reward": 0.58}]
    replay = MetricsReplay.from_path(_write_run(tmp_path / "rl1", metrics, {"seed": 0}))
    url = replay.send("stargazer")
    run = runs[0]
    assert run.arguments == {"project": "stargazer", "name": "rl1", "config": {"seed": 0}, "tags": ["replay"]}
    assert run.logged == [(0, {"reward": 0.5}), (10, {"reward": 0.6, "test/reward": 0.58})]
    assert run.finished and url == StubRun.url
