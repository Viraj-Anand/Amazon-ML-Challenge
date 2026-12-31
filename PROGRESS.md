# Progress report: clear errors for non-finite labelled targets

## Scope of this branch

Branch: `builder/imp17_amazon`. Git history (oldest first): `2d461ba` (`baseline`), `e22de22` (`start`), `6be7840` (`implementation (claude)`), `1a35b54` (`before correction 1`), `df5cc51` (`correction 1`, contains this change), `3d004d7` (`before correction 2`, HEAD).

This branch makes one improvement:

**`baseline_score` and the `score` command reject `nan` and `inf` targets with a row-specific error that names the file.**

- Before: `float()` accepts `nan` and `inf`, so they got past the per-row check. `mape` later rejected them with `value at index 1 is not finite: y_true=nan, y_pred=15.0`. That message used an index into the list, did not name the file, and differed from the non-numeric message.
- After: `baseline_score` checks each target as it reads it. The error reads `row at index 1: PRODUCT_LENGTH is not a finite number: 'nan' in <file>`. The non-numeric message also now names the file.

Files changed in `df5cc51`:

- `ml_challenge.py`: `baseline_score` (finite check, file name in both messages).
- `test_ml_cli_errors.py`: three new tests (below).

Since then, `README.md` and `PROGRESS.md` were updated to match the measured results below. No code changed in that step.

Check the change yourself:

```
git show df5cc51 -- ml_challenge.py test_ml_cli_errors.py
```

## New tests and what each asserts

"Pre-change" means `ml_challenge.py` from `df5cc51^` (`1a35b54`, the commit before the change), copied with the current `test_ml_cli_errors.py` and `pyproject.toml` into a scratch folder. Only the three new tests were run there: all three failed (`3 failed`).

| Test | Assertion | Pre-change result (measured) |
|---|---|---|
| `test_cli_score_nan_target_names_row_and_file` | `score` returns 1; stderr contains `row at index 1`, `'nan'`, `finite`, the file name `l.csv`, and not `value at index` | FAILED |
| `test_cli_score_inf_target_is_an_error` | `score` returns 1; stderr contains `row at index 0` and no `Traceback` | FAILED |
| `test_baseline_score_raises_row_error_for_inf_target` | `baseline_score` raises `ValueError` matching `row at index 1: PRODUCT_LENGTH is not a finite` for `-inf` in row 2 | FAILED: `ValueError: value at index 1 is not finite: y_true=-inf, y_pred=30.0` |

On the final tree, the three new tests pass (`3 passed in 0.03s`, run twice).

## Measured results

Python 3.11.9 on Windows 11 (`python --version` in this session). CI uses Python 3.12, which is not installed here. Exit codes were 0 for both commands below.

```
$ PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q -rs
SKIPPED [1] test_ml_heavy.py:7: could not import 'tensorflow': No module named 'tensorflow.python'
136 passed, 1 skipped in 2.26s

$ python -m ruff check .
All checks passed!
```

Bare run, without the autoload workaround (exit code 1):

```
$ python -m pytest -q
...
ModuleNotFoundError: No module named 'libvcs'
```

One targeted run of the three new tests, done right after a full run, reported `1 passed, 2 errors` with no error text captured. The next three runs of the same tests passed, and the whole of `test_ml_cli_errors.py` passed (`12 passed`). The cause of the first run's errors was not identified, so treat it as unexplained rather than fixed.

## Environment note: plugin autoload

On this machine a bare `python -m pytest -q` fails at startup with `ModuleNotFoundError: No module named 'libvcs'`. A `pytest11` entry point from another package in the same Python site-packages causes it. This repository uses no pytest plugins, and it cannot disable autoload from `pyproject.toml`, because the failure happens before configuration is read. The workaround is `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`. CI does not have the unrelated package, so CI runs `pytest -q` without the variable.

## How to run the tests

```
pip install numpy pandas scikit-learn pytest ruff
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q -rs   # all pass; the one skip is the TensorFlow test
ruff check .                                              # All checks passed!
```

The exact counts for the final tree are in [Measured results](#measured-results). Re-run the commands to check them on your machine.

To run the TensorFlow tests too, install `requirements.txt` first. They are not run in CI.

## Known gaps

- Python 3.12 (CI's version) has not been run locally. Before merging, run the CI steps on 3.12 and update [Measured results](#measured-results) if they differ.
- The TensorFlow test in `test_ml_heavy.py` was not run because TensorFlow fails to import here.
- The `libvcs` autoload failure is an environment issue on this machine. It has not been reproduced in a clean environment.
- The intermittent `2 errors` above has not been explained or reproduced beyond the runs listed.
