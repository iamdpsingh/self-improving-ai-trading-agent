# Complete reference predictors — 2026-12-05

Freshly trained Ridge, histogram GBM and PyTorch MLP artifacts using **original synthetic data only**, seed `20261205`, 400 chronological bars. No persistent legacy Project 81 model database or private training dataset was found in this workspace. These examples do not reconstruct unknown user models or establish real-market performance.

All three `trading-agent-predictor-v1` JSON artifacts include their learned state, training normalization and output gain. Their predictions match the fitted sklearn/PyTorch models in fresh processes (`atol=rtol=1e-5`). File hashes and dataset/holdout identities are in [manifest.json](manifest.json). The reload fixtures preserve validation inputs and fitted-model expected outputs.

The unchanged default policy uses minimum validation Sharpe improvement `0.10`, DSR `0.80`, holdout Sharpe `0.0`, maximum stress drawdown `0.25`, and the default independent risk limits. Only the validation-selected candidate is scored on holdout. [Acceptance results](acceptance.json): Ridge passed. All models remain **unpromoted**; GBM and MLP are reference predictors without holdout acceptance approval.

Load a reference predictor without fitting:

```python
import json
from pathlib import Path
from self_improving_trading_agent.artifacts import predict_artifact

folder = Path("examples/retrained-reference-2026-12-05")
artifact = json.loads((folder / "ridge_alpha.json").read_text())
fixture = json.loads((folder / "ridge_alpha-reload-check.json").read_text())
signals = predict_artifact(artifact, fixture["rows"])
```

Each row uses the fixed feature order: `ret1`, `mom5`, `mom20`, `vol10`, `vol20`, `vol_ratio`. These are engineered features, not raw OHLCV fields. The same loading function supports the other two artifact files.

To reproduce this experiment, run from this repository with a **new output and state directory**:

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python scripts/retrain_reference.py \
  --out .local/reference-reproduction \
  --root .local/reference-reproduction-state
```

Reproducing a frozen synthetic experiment is not a new independent quality evaluation. Real retraining requires the original authorized training data and a fresh evaluation partition. Existing state/output directories are rejected. The script never activates models; the local reference database and audit key stay under ignored `.local/` and are not published.
