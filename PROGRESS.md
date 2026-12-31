# Progress report: Amazon ML Challenge helpers

## Status

Measured results (Windows 11, Python 3.11.9):

- **CI-style venv** (only numpy, pandas, scikit-learn, pytest and ruff, as in `.github/workflows/tests.yml`, no TensorFlow):
  - `python -m pytest -q -rs`: `SKIPPED [1] test_ml_heavy.py:7: could not import 'tensorflow': No module named 'tensorflow'` then `133 passed, 1 skipped in 2.46s`, exit 0.
  - `python -m pytest -q`: `133 passed, 1 skipped in 1.98s`, exit 0.
  - `ruff check .`: `All checks passed!`
- **Full-stack venv** (`pip install -r requirements.txt` plus pytest, TensorFlow 2.22.1, numpy 2.4.6, scikit-learn 1.9.1, pytest 9.2.0):
  - `python -m pytest -q -rs` and `python -m pytest -q`: `139 passed in 8.67s` and `139 passed in 8.69s`, exit 0 for both.
  - `python -m pytest -v test_ml_heavy.py`: all 6 TensorFlow tests `PASSED` (`6 passed in 8.28s`).
- CI runs Python 3.12. These runs used Python 3.11, so 3.12 is not yet verified.
- The 3 hygiene tests in `test_repo_hygiene.py` skip outside a git checkout. They run and pass inside one.

## What was wrong

1. `ml_challenge.py` imported numpy and pandas at module level, so `pytest` failed at collection (`ModuleNotFoundError: numpy`) before any test ran.
2. `test_ml_challenge.py` tested an API the module did not have: `load_data`, `select_features`, `train_test_split_data`, `scale_features`, `challenge_score`, `save_submission`, `load_submission` and `run_pipeline`. Several of its expectations also disagreed with the module (for example `ValueError` versus `KeyError`, and `evaluate_model` returning 2 values versus 3).
3. `trim_percentiles` in the module was a pandas function, so the stdlib path did not exist.
4. The `detect_outliers_iqr` path had the same problem: it used numpy on 2-D arrays, and its tests expected a different return type.
5. Error messages used non-ASCII hyphens (`non‑negative`).
6. `scale_data` and `predict` relied on pandas types in their signatures.

## What changed

### `ml_challenge.py` (rewritten)

- **Stdlib only at import time.** No numpy, pandas, scikit-learn or TensorFlow imports at module level. A test checks this with `ast`.
- **Statistics:**
  - `_percentile`: linear interpolation, matching numpy's default. Checked against `np.percentile` on 4,000 random cases with zero mismatches.
  - `detect_outliers_iqr` and `remove_outliers_iqr`: pure Python, 1-D lists. Both raise `ValueError` on empty input.
  - `trim_percentiles`: takes a list of dict rows; keeps rows strictly inside the quantile range; returns `[]` for empty input.
- **Scoring:**
  - `mape(y_true, y_pred, eps=1e-12)`: returns a fraction. The `eps` guard handles zero true values.
  - `challenge_score`: `clamp(100 * (1 - MAPE), 0, 100)`.
- **CSV I/O:**
  - `load_rows`: uses `csv.DictReader`; raises `FileNotFoundError`, or `ValueError` for a file with no header.
  - `save_submission`: writes `PRODUCT_ID,PRODUCT_LENGTH`; creates the directory if needed.
  - `load_submission`: checks the exact header.
- **Heavy helpers (lazy imports, same names as before):**
  - `scale_data`: fits `RobustScaler` on the training rows only. The old version also fitted on the test set in the notebook; the README records that as a known mistake.
  - `build_model`: rejects `input_dim < 1`.
  - `train_model`, `evaluate_model`, `predict`: `evaluate_model` returns `(mae, mape, score)`.
- **Removed:** the old pandas-based `split_data`. Nothing in the repo imported it (`train.ipynb` does not reference `ml_challenge`).

### `test_ml_challenge.py` (rewritten)

The stdlib-only tests in this file cover:
- percentile parity with the expected values, plus its error cases;
- outlier detection and removal, including empty input, negative and zero factors;
- trimming, including strict bounds, empty input, missing key, and invalid bounds;
- scoring: perfect prediction, a known value (MAPE 15% gives 85), clamping at 0, the zero-true-value guard, a constant target, and the length and eps errors;
- CSV round trips, missing files, empty files, and a wrong header;
- a check that the core module has no top-level heavy imports.

### `test_ml_heavy.py` (new)

Starts with `pytest.importorskip` for `numpy`, `sklearn` and `tensorflow`, so it is skipped rather than errored when they are missing. It covers `scale_data` (fit on train only), `build_model` architecture and validation, `train_model` history, `evaluate_model` agreeing with `challenge_score`, and `predict` output shape.

## How to run the tests

```
pip install pytest                 # the stdlib-only tests need nothing else
python -m pytest -q -rs            # CI-style venv: 133 passed, 1 skipped (TensorFlow missing)
```

To run the heavy tests too, install the full stack first:

```
pip install -r requirements.txt pytest
python -m pytest -v test_ml_heavy.py   # 6 passed here
```

## Known gaps and next steps

- The TensorFlow tests pass in a full-stack venv (see Status). CI does not install TensorFlow, so they are skipped in CI and only run when someone installs `requirements.txt`.
- `train.ipynb` is unchanged. It still has its own copy of the pipeline and the known issues listed in `README.md` (the test-set scaler refit, and no saved submission).
- Next steps: add a CI job that installs `requirements.txt` so `test_ml_heavy.py` runs in CI; move the notebook's pipeline onto these helpers, so the notebook and the tests use the same code; save the submission file from the notebook.
