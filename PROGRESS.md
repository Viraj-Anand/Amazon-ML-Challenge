# Progress report: imp18

## Branch and commits

Branch: `builder/imp18_amazon`. HEAD is `e63fb54`. Commits, oldest first (`git log --oneline`):

- `2cb0d62` (`baseline`): the project files. It also committed 378 generated pytest temp files under `pytest-of-unknown/`.
- `713db02` (`start`): no file changes.
- `eb8f260` (`implementation (claude)`): the change described below.
- `0c919cf` (`before correction 1`): no file changes.
- `614a3d3` (`correction 1`): changes `PROGRESS.md` only.
- `e63fb54` (`before correction 2`, HEAD): no file changes.

## What eb8f260 changes

`git show --stat eb8f260` (summary and the `.gitignore` line; the other 378 lines are deletions of `pytest-of-unknown/...` files):

```
 .gitignore                                                          | 1 +
 ...  (378 files under pytest-of-unknown/pytest-0/ deleted)
 379 files changed, 1 insertion(+), 1084 deletions(-)
```

- `.gitignore`: adds `pytest-of-*/`. The existing entries (`__pycache__/`, `*.pyc`, `.pytest_cache/`, `.env`) are unchanged.
- Removes 378 generated pytest temp files from git. Test runs wrote them into the repo, and the baseline had committed them, so they showed up in every diff.
- `test_repo_hygiene.py` checks the rule: `.gitignore` keeps its entries, pytest artifacts match an ignore rule, and none are tracked. The git-based checks skip outside a git checkout.

**Correction to earlier notes:** `eb8f260` does not change `ml_challenge.py` or `test_ml_cli_errors.py`. The NaN/inf change is not in this branch's commit. `git log -S "is not a finite number"` finds only `2cb0d62` (`baseline`). The finite check in `baseline_score` and the three tests for it (`test_cli_score_nan_target_names_row_and_file`, `test_cli_score_inf_target_is_an_error`, `test_baseline_score_raises_row_error_for_inf_target`) are already in the baseline. This branch did not add them.

## Measured results

Python 3.11.9 on Windows 11. Two runs on the same tree, both with the output pasted from the run:

**1. Clean virtual environment** (`venv` containing only `numpy pandas scikit-learn pytest ruff`, no TensorFlow, created outside the repo):

```
$ PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q -rs
........................................................................ [ 52%]
................................................................         [100%]
=========================== short test summary info ===========================
SKIPPED [1] test_ml_heavy.py:7: could not import 'tensorflow': No module named 'tensorflow'
136 passed, 1 skipped in 4.75s

$ python -m ruff check .
All checks passed!
```

**2. System Python** (the only interpreter on this machine, which has numpy, pandas, scikit-learn, pytest and ruff installed):

```
$ PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q -rs
........................................................................ [ 52%]
................................................................         [100%]
=========================== short test summary info ===========================
SKIPPED [1] test_ml_heavy.py:7: could not import 'tensorflow': No module named 'tensorflow.python'
136 passed, 1 skipped in 3.57s

$ python -m ruff check .
All checks passed!
```

- The skip count is **1**. `test_ml_heavy.py` calls `pytest.importorskip("tensorflow")` at module level, so its six tests are skipped as one entry when TensorFlow is absent.
- **With TensorFlow: not run.** I tried to install `requirements.txt` into a clean venv, but the install failed with `No space left on device` (the C: drive had about 1.1 GB free). The six TensorFlow tests have not been executed on this machine.
- **Python 3.12 (CI's version): not run.** `py -0p` lists only Python 3.11, so no 3.12 interpreter is available here. The repo has no git remote, so the GitHub Actions workflow has not run either. The CI steps (`pip install numpy pandas scikit-learn pytest`, `pip install ruff`, `ruff check .`, `pytest -q`) have not been run on 3.12.
- The hygiene tests were checked in both modes. In the git checkout, `test_repo_hygiene.py` gives `3 passed`. In a copy with no `.git` directory, it gives `1 passed, 2 skipped` (`not a git checkout`).

## Environment note: plugin autoload

On this machine a bare `python -m pytest -q` (system Python) fails at startup with `ModuleNotFoundError: No module named 'libvcs'`. A `pytest11` entry point from another package in the system site-packages causes it. The repo uses no pytest plugins, and `pyproject.toml` cannot prevent this, because the failure happens before configuration is read. The workaround is `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`. The clean venv does not contain `libvcs`, so it does not hit this failure. CI does not have that package.

## How to run the tests

```
pip install numpy pandas scikit-learn pytest ruff
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q -rs   # 136 passed, 1 skipped (TensorFlow module, when TF is absent)
ruff check .                                              # All checks passed!
```

Install `requirements.txt` to run the six TensorFlow tests too. They are not run in CI.

## Known gaps

- Python 3.12 has not been run. Before merging, run the CI steps on 3.12, or push the branch and read the GitHub Actions result, then record the outcome here.
- The six TensorFlow tests in `test_ml_heavy.py` have not been run. TensorFlow could not be installed on this machine (disk space).
- The `libvcs` autoload failure is an environment issue on this machine. It is not reproduced in the clean venv.
