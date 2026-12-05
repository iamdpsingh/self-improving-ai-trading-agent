"""Keep the actual published trained predictors usable and protect existing state."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from self_improving_trading_agent.artifacts import predict_artifact

REPO = Path(__file__).resolve().parents[1]
BUNDLE = REPO / "examples/retrained-reference-2026-12-05"


@pytest.mark.parametrize("model_id", ["ridge_alpha", "hist_gbm", "pytorch_mlp"])
def test_published_trained_artifact_matches_fitted_model(model_id):
    manifest = json.loads((BUNDLE / "manifest.json").read_text())
    entry = next(r for r in manifest["models"] if r["model_id"] == model_id)
    path = BUNDLE / entry["artifact"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]
    artifact = json.loads(path.read_text())
    fixture = json.loads((BUNDLE / f"{model_id}-reload-check.json").read_text())
    assert artifact == fixture["artifact"]
    np.testing.assert_allclose(
        predict_artifact(artifact, fixture["rows"]), fixture["expected"], atol=1e-5, rtol=1e-5
    )
    assert manifest["promoted"] is False and manifest["legacy_user_records_migrated"] == 0


@pytest.mark.parametrize("existing", ["output", "state"])
def test_retraining_refuses_to_overwrite_existing_paths(tmp_path, existing):
    out, state = tmp_path / "out", tmp_path / "state"
    protected = out if existing == "output" else state
    protected.mkdir()
    sentinel = protected / "keep.txt"
    sentinel.write_text("existing user data")
    result = subprocess.run(  # noqa: S603 — fixed local reference script, no shell
        [
            sys.executable,
            str(REPO / "scripts/retrain_reference.py"),
            "--out",
            str(out),
            "--root",
            str(state),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 2
    assert sentinel.read_text() == "existing user data"
    assert sorted(p.name for p in protected.iterdir()) == ["keep.txt"]
    assert not (state if existing == "output" else out).exists()
