"""The Kaggle runner must only call scripts that exist, in the right order."""
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_runner_registers_splits_then_trains(tmp_path, monkeypatch):
    runner = runpy.run_path(str(ROOT / "kaggle" / "runner_notebook.py"))
    calls = []
    monkeypatch.setitem(runner["main"].__globals__, "sh", lambda cmd, cwd=None: calls.append(cmd))
    monkeypatch.setattr(sys, "argv", ["x", "--workdir", str(tmp_path / "w"), "--skip-install"])
    runner["main"]()

    steps = [c[1] for c in calls if c[0] == sys.executable]
    assert steps == ["scripts/register_dataset.py", "src/train/splits.py", "src/train/train.py"]
    assert all((ROOT / s).is_file() for s in steps)
