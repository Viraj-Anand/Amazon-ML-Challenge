"""ml_challenge.py - helpers for the Amazon ML Challenge (product length regression).

The core helpers are pure Python (stdlib only) so they can be tested anywhere.
The heavy ML dependencies (numpy, scikit-learn, TensorFlow) are imported lazily
inside the functions that need them, so importing this module never fails
because those packages are missing.
"""
from __future__ import annotations

import csv
import math
import os
import statistics
import sys
import warnings
from typing import TYPE_CHECKING, Any, Dict, List, Sequence, Tuple

if TYPE_CHECKING:  # imported for type checkers only; never at runtime
    import numpy as np

TARGET = "PRODUCT_LENGTH"
ID_COLUMN = "PRODUCT_ID"
TYPE_COLUMN = "PRODUCT_TYPE_ID"
EPS = 1e-12


# ---------------------------------------------------------------------------
# Statistics helpers (stdlib only)
# ---------------------------------------------------------------------------

def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile (matches numpy's default). q in [0, 100]."""
    n = len(sorted_vals)
    if n == 0:
        raise ValueError("cannot compute percentile of empty data")
    if not 0 <= q <= 100:
        raise ValueError("q must be between 0 and 100")
    pos = (n - 1) * q / 100.0
    lo, hi = math.floor(pos), math.ceil(pos)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def _iqr_bounds(values: Sequence[float], iqr_factor: float) -> Tuple[float, float]:
    """Return the (lower, upper) IQR fences for values. Raises ValueError on bad input."""
    if len(values) == 0:
        raise ValueError("data must not be empty")
    # Reject NaN and inf too: inf * 0 (zero IQR) gives NaN fences, which silently drop every value.
    if not (math.isfinite(iqr_factor) and iqr_factor >= 0):
        raise ValueError("iqr_factor must be a finite non-negative number")
    s = sorted(float(v) for v in values)
    if not all(math.isfinite(v) for v in s):
        raise ValueError("data must be finite (no NaN or infinity)")
    q1, q3 = _percentile(s, 25), _percentile(s, 75)
    iqr = q3 - q1
    return q1 - iqr_factor * iqr, q3 + iqr_factor * iqr


def detect_outliers_iqr(values: Sequence[float], iqr_factor: float = 1.5) -> List[float]:
    """Return the values outside the IQR fences. Raises ValueError on empty input."""
    lower, upper = _iqr_bounds(values, iqr_factor)
    floats = [float(v) for v in values]
    return [v for v in floats if v < lower or v > upper]


def remove_outliers_iqr(values: Sequence[float], iqr_factor: float = 1.5) -> List[float]:
    """Return the values inside the IQR fences. Raises ValueError on empty input."""
    lower, upper = _iqr_bounds(values, iqr_factor)
    floats = [float(v) for v in values]
    return [v for v in floats if lower <= v <= upper]


def trim_percentiles(rows: List[Dict], lower: float = 0.1, upper: float = 0.9, key: str = TARGET) -> List[Dict]:
    """Keep rows whose `key` is strictly inside the (lower, upper) quantile range.

    `rows` is a list of dicts (for example from `load_rows`). Empty input gives [].
    A non-numeric or infinite value raises ValueError naming the row index and value;
    rows whose value is NaN are dropped (with a warning) before the quantiles are computed.
    """
    if not (0 <= lower < upper <= 1):
        raise ValueError("Invalid percentile bounds")
    if not rows:
        return []
    if any(key not in r for r in rows):
        raise ValueError(f"rows must contain '{key}'")
    kept = []  # (value, row) pairs with non-NaN values
    dropped = 0
    for i, r in enumerate(rows):
        raw = r[key]
        try:
            value = float(raw)
        except (TypeError, ValueError):
            raise ValueError(f"row at index {i}: {key} is not a number: {raw!r}") from None
        if math.isnan(value):
            dropped += 1
            continue
        if math.isinf(value):
            raise ValueError(f"row at index {i}: {key} is not finite: {raw!r}")
        kept.append((value, r))
    if dropped:
        warnings.warn(f"trim_percentiles dropped {dropped} row(s) with NaN {key}")
    if not kept:
        return []
    s = sorted(v for v, _ in kept)
    lo_v = _percentile(s, lower * 100)
    hi_v = _percentile(s, upper * 100)
    return [r for v, r in kept if lo_v < v < hi_v]


def mape(y_true: Sequence[float], y_pred: Sequence[float], eps: float = EPS) -> float:
    """Mean absolute percentage error, as a fraction (0.1 == 10%).

    Each term is |y - p| / max(|y|, eps); the eps guard avoids division by zero.
    Raises ValueError naming the first index whose y_true or y_pred is NaN or infinite.
    """
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    if len(y_true) == 0:
        raise ValueError("cannot score empty data")
    # Reject NaN and inf: eps=inf makes every error 0 (a perfect score), and NaN
    # does not guard against division by zero.
    if not (math.isfinite(eps) and eps > 0):
        raise ValueError("eps must be a positive finite number")
    pairs = []
    for i, (t, p) in enumerate(zip(y_true, y_pred)):
        try:
            ft, fp = float(t), float(p)
        except (TypeError, ValueError):
            raise ValueError(
                f"value at index {i} is not a number: y_true={t!r}, y_pred={p!r}"
            ) from None
        if not (math.isfinite(ft) and math.isfinite(fp)):
            raise ValueError(f"value at index {i} is not finite: y_true={t!r}, y_pred={p!r}")
        pairs.append((ft, fp))
    errors = [abs(ft - fp) / max(abs(ft), eps) for ft, fp in pairs]
    return sum(errors) / len(errors)


def challenge_score(y_true: Sequence[float], y_pred: Sequence[float], eps: float = EPS) -> float:
    """Challenge score = clamp(100 * (1 - MAPE), 0, 100)."""
    return min(100.0, max(0.0, 100.0 * (1.0 - mape(y_true, y_pred, eps))))


# ---------------------------------------------------------------------------
# CSV I/O (stdlib only)
# ---------------------------------------------------------------------------

def _read_rows_with_lines(path: str) -> List[Tuple[int, Dict[str, str]]]:
    """Like load_rows but pairs each row with its 1-based file line (blank lines are skipped by csv).

    Raises ValueError naming the line of any row with more or fewer fields than the
    header. csv.DictReader would otherwise fill short rows with None and collect extra
    fields under a None key, which later turns into "None" or an empty cell.
    """
    lines_read = 0  # physical lines pulled from the file; csv.Error can fire mid-line

    def counted_lines(fh):
        nonlocal lines_read
        for line in fh:
            lines_read += 1
            yield line

    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(counted_lines(fh))
        try:
            fieldnames = reader.fieldnames
            if fieldnames is None:
                raise ValueError(f"file has no header row: {path}")
            width = len(fieldnames)
            numbered = []
            for row in reader:
                line = reader.line_num
                if None in row:
                    raise ValueError(
                        f"line {line}: has more fields than the header ({width})"
                    )
                if any(value is None for value in row.values()):
                    raise ValueError(
                        f"line {line}: has fewer fields than the header ({width})"
                    )
                numbered.append((line, row))
        except csv.Error as exc:
            # e.g. "field larger than field limit": report it like other bad rows
            # instead of letting a raw csv.Error escape the CLI as a traceback.
            raise ValueError(
                f"line {lines_read}: cannot parse CSV: {exc}"
            ) from exc
        return numbered


def load_rows(path: str) -> List[Dict[str, str]]:
    """Read a CSV file into a list of dict rows. Raises FileNotFoundError or ValueError."""
    return [row for _, row in _read_rows_with_lines(path)]


def save_submission(path: str, ids: Sequence[Any], predictions: Sequence[float]) -> None:
    """Write a submission CSV with columns PRODUCT_ID, PRODUCT_LENGTH.

    Validates everything before the file is opened, so a bad input never leaves a
    partial file behind. Raises ValueError for mismatched lengths, blank or duplicate
    ids, and predictions that are not finite numbers.
    """
    if len(ids) != len(predictions):
        raise ValueError("ids and predictions must have the same length")
    seen = set()
    for i, raw_id in enumerate(ids):
        if raw_id is None:
            raise ValueError(f"id at index {i} is None; {ID_COLUMN} must not be empty")
        pid = str(raw_id).strip()
        if not pid:
            raise ValueError(f"id at index {i} is blank; {ID_COLUMN} must not be empty")
        if pid in seen:
            raise ValueError(f"duplicate {ID_COLUMN} {pid!r}")
        seen.add(pid)
    values = []
    for i, pred in enumerate(predictions):
        try:
            value = float(pred)
        except (TypeError, ValueError):
            value = math.nan
        if not math.isfinite(value):
            raise ValueError(f"prediction at index {i} is not a finite number: {pred!r}")
        values.append(value)
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow([ID_COLUMN, TARGET])
        writer.writerows(zip(ids, values))


def load_submission(path: str) -> List[Dict[str, str]]:
    """Read a submission CSV, check its columns and every row.

    Raises ValueError naming the line of the first blank or repeated id, or of
    a length that is blank, not a number, or not finite.
    """
    numbered = _read_rows_with_lines(path)
    with open(path, newline="", encoding="utf-8-sig") as fh:
        header = next(csv.reader(fh), [])
    if header != [ID_COLUMN, TARGET]:
        raise ValueError(f"submission header must be {[ID_COLUMN, TARGET]}, got {header}")
    seen = set()
    for line, row in numbered:
        pid = (row[ID_COLUMN] or "").strip()
        if not pid:
            raise ValueError(f"line {line}: blank {ID_COLUMN}")
        if pid in seen:
            raise ValueError(f"line {line}: duplicate {ID_COLUMN} {pid!r}")
        seen.add(pid)
        try:
            value = float(row[TARGET])
        except (TypeError, ValueError):
            value = math.nan
        if not math.isfinite(value):
            raise ValueError(f"line {line}: {TARGET} is not a finite number: {row[TARGET]!r}")
    return [row for _, row in numbered]


def compute_mae(submission_path: str, truth_path: str) -> float:
    """Mean absolute error between a submission CSV and a truth CSV.

    Both files need PRODUCT_ID and PRODUCT_LENGTH columns (the truth file may
    have more columns, such as train.csv). Rows are matched by PRODUCT_ID, so
    row order does not matter. Raises ValueError if the two files do not cover
    the same set of product ids, if the truth has a duplicate or a non-finite
    length, or if there are no rows to score.
    """
    submission = load_submission(submission_path)
    truth_numbered = _read_rows_with_lines(truth_path)
    # Check the header, not the first row, so a header-only file is also caught.
    with open(truth_path, newline="", encoding="utf-8-sig") as fh:
        truth_header = next(csv.reader(fh), [])
    for column in (ID_COLUMN, TARGET):
        if column not in truth_header:
            raise ValueError(f"truth file must contain {column}: {truth_path}")

    truth: Dict[str, float] = {}
    for line, row in truth_numbered:
        pid = (row[ID_COLUMN] or "").strip()
        if not pid:
            raise ValueError(f"truth line {line}: blank {ID_COLUMN}")
        if pid in truth:
            raise ValueError(f"truth line {line}: duplicate {ID_COLUMN} {pid!r}")
        try:
            value = float(row[TARGET])
        except (TypeError, ValueError):
            value = math.nan
        if not math.isfinite(value):
            raise ValueError(f"truth line {line}: {TARGET} is not a finite number: {row[TARGET]!r}")
        truth[pid] = value

    predicted: Dict[str, float] = {
        (row[ID_COLUMN] or "").strip(): float(row[TARGET]) for row in submission
    }
    missing = sorted(set(truth) - set(predicted))
    extra = sorted(set(predicted) - set(truth))
    if missing or extra:
        raise ValueError(
            f"submission and truth ids differ: {len(missing)} missing from submission "
            f"(e.g. {missing[:3]}), {len(extra)} not in truth (e.g. {extra[:3]})"
        )
    if not predicted:
        raise ValueError("cannot compute MAE of empty data")
    errors = [abs(predicted[pid] - truth[pid]) for pid in predicted]
    return sum(errors) / len(errors)


# ---------------------------------------------------------------------------
# Baseline: median length per product type (stdlib only)
# ---------------------------------------------------------------------------

def median_by_type_predictions(train_rows: Sequence[Dict], test_rows: Sequence[Dict]) -> List[float]:
    """Predict each test row's length as the median training length of its product type.

    Test rows whose PRODUCT_TYPE_ID does not appear in train_rows get the median of
    all training lengths. Returns one prediction per test row, in the same order.
    """
    if not train_rows:
        raise ValueError("train_rows must not be empty")
    by_type: Dict[str, List[float]] = {}
    all_lengths: List[float] = []
    for i, r in enumerate(train_rows):
        try:
            ptype = str(r[TYPE_COLUMN]).strip()
            value = float(r[TARGET])
        except (KeyError, TypeError, ValueError):
            raise ValueError(
                f"train row at index {i} needs {TYPE_COLUMN} and a numeric {TARGET}"
            ) from None
        if not math.isfinite(value):
            raise ValueError(f"train row at index {i}: {TARGET} is not finite: {r[TARGET]!r}")
        by_type.setdefault(ptype, []).append(value)
        all_lengths.append(value)
    medians = {ptype: statistics.median(vals) for ptype, vals in by_type.items()}
    overall = statistics.median(all_lengths)
    predictions = []
    for i, r in enumerate(test_rows):
        if TYPE_COLUMN not in r:
            raise ValueError(f"test row at index {i} has no {TYPE_COLUMN}")
        ptype = str(r[TYPE_COLUMN]).strip()
        predictions.append(medians.get(ptype, overall))
    return predictions


def write_median_by_type_submission(train_path: str, test_path: str, out_path: str) -> None:
    """Write the median-by-type baseline to a submission CSV at out_path.

    Reads the training and test CSVs, predicts each test row with
    median_by_type_predictions and saves PRODUCT_ID, PRODUCT_LENGTH via save_submission.
    """
    train_rows = load_rows(train_path)
    test_rows = load_rows(test_path)
    # Check the header, not the first row, so a header-only file is also caught.
    if ID_COLUMN not in _read_header(test_path):
        raise ValueError(f"test file must contain {ID_COLUMN}: {test_path}")
    predictions = median_by_type_predictions(train_rows, test_rows)
    save_submission(out_path, [r[ID_COLUMN] for r in test_rows], predictions)


def product_types_missing_from_train(train_rows: Sequence[Dict], test_rows: Sequence[Dict]) -> List[str]:
    """Return the sorted PRODUCT_TYPE_IDs that appear in test_rows but not in train_rows.

    Types are compared after stripping whitespace, as in median_by_type_predictions.
    Each missing type is listed once. Empty train_rows is allowed, in which case every
    test type is missing. Raises ValueError if a row has no PRODUCT_TYPE_ID.
    """
    for i, r in enumerate(train_rows):
        if TYPE_COLUMN not in r:
            raise ValueError(f"train row at index {i} has no {TYPE_COLUMN}")
    for i, r in enumerate(test_rows):
        if TYPE_COLUMN not in r:
            raise ValueError(f"test row at index {i} has no {TYPE_COLUMN}")
    train_types = {str(r[TYPE_COLUMN]).strip() for r in train_rows}
    test_types = {str(r[TYPE_COLUMN]).strip() for r in test_rows}
    return sorted(test_types - train_types)


# ---------------------------------------------------------------------------
# Heavy ML helpers (lazy imports: numpy / scikit-learn / TensorFlow)
# ---------------------------------------------------------------------------

def scale_data(X_train: Any, X_test: Any) -> Tuple[Any, Any, Any]:
    """Fit a RobustScaler on X_train only and transform both sets.

    X_train and X_test are 2-D array-likes (for example numpy arrays or DataFrames).
    Returns (scaler, X_train_scaled, X_test_scaled). Fitting on the training
    rows only avoids leaking test-set statistics into the model.
    """
    from sklearn.preprocessing import RobustScaler

    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return scaler, X_train_scaled, X_test_scaled


def build_model(input_dim: int) -> Any:
    """Build the dense network used in the notebook (4 hidden layers, 1 output).

    Returns a compiled Keras model (Adam, MSE loss, MAE metric). Raises ValueError
    if input_dim is less than 1. Imports TensorFlow only when called.
    """
    if input_dim < 1:
        raise ValueError("input_dim must be at least 1")
    import tensorflow as tf
    from tensorflow.keras import layers

    model = tf.keras.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(128, activation="relu"),
        layers.Dense(256, activation="relu"),
        layers.Dense(256, activation="relu"),
        layers.Dense(128, activation="relu"),
        layers.Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return model


def train_model(
    model: Any,
    X_train: Any,
    y_train: Any,
    X_val: Any,
    y_val: Any,
    epochs: int = 20,
    verbose: int = 0,
) -> Any:
    """Fit the model and return the Keras History object.

    epochs defaults to 20, as in the notebook. Validation metrics are computed on
    (X_val, y_val) after each epoch.
    """
    return model.fit(X_train, y_train, epochs=epochs, validation_data=(X_val, y_val), verbose=verbose)


def evaluate_model(model: Any, X_test: Any, y_test: Any) -> Tuple[float, float, float]:
    """Return (MAE, MAPE, challenge score) on the given data.

    MAE is in the same units as PRODUCT_LENGTH. MAPE is a fraction (0.1 == 10%).
    The challenge score is clamp(100 * (1 - MAPE), 0, 100).
    """
    import numpy as np

    y_pred = np.asarray(model.predict(X_test)).flatten()
    y_true = np.asarray(y_test, dtype=float).flatten()
    mae = float(np.mean(np.abs(y_true - y_pred)))
    y_true, y_pred = y_true.tolist(), y_pred.tolist()
    return mae, mape(y_true, y_pred), challenge_score(y_true, y_pred)


def predict(model: Any, scaler: Any, X: Any) -> "np.ndarray":
    """Scale X with a fitted scaler and return predictions as a 1-D array.

    scaler must already be fitted (see scale_data). Raises ValueError if X has
    no rows (consistent with the other helpers).
    """
    if X is None or len(X) == 0:
        raise ValueError("X must contain at least one row")
    import numpy as np

    X_scaled = scaler.transform(X)
    return np.asarray(model.predict(X_scaled)).flatten()


# ---------------------------------------------------------------------------
# Script entry point: a quick stdlib-only sanity check (no ML libraries needed)
# ---------------------------------------------------------------------------

def _read_header(path: str) -> List[str]:
    """Return the header row of a CSV file (empty list if the file is empty)."""
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return next(csv.reader(fh), [])


def baseline_score(train_path: str, test_path: str) -> float:
    """Challenge score of the median-by-type baseline on a labelled file.

    test_path must contain TARGET (e.g. a held-out slice of train.csv); the
    baseline is fitted on train_path only. Raises ValueError, naming the file
    or row, if the labelled file lacks TARGET or has a non-numeric value there.
    """
    train_rows, test_rows = load_rows(train_path), load_rows(test_path)
    if TARGET not in _read_header(test_path):
        raise ValueError(f"labelled file must contain {TARGET}: {test_path}")
    truths = []
    for i, r in enumerate(test_rows):
        try:
            value = float(r[TARGET])
        except (TypeError, ValueError):
            raise ValueError(
                f"row at index {i}: {TARGET} is not a number: {r[TARGET]!r} "
                f"in {test_path}"
            ) from None
        # float() accepts 'nan' and 'inf'; catch them here so the error names the row
        # and file, instead of the generic mape message.
        if not math.isfinite(value):
            raise ValueError(
                f"row at index {i}: {TARGET} is not a finite number: {r[TARGET]!r} "
                f"in {test_path}"
            )
        truths.append(value)
    preds = median_by_type_predictions(train_rows, test_rows)
    return challenge_score(truths, preds)


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point. Returns 0 on success, 1 on a data or file error.

    Subcommands: ``baseline TRAIN TEST OUT`` writes a submission CSV, and
    ``score TRAIN LABELLED`` prints the baseline's challenge score. Missing files
    and invalid data print a single ``error:`` line to stderr (no traceback) and
    return 1. Invalid arguments exit through argparse (SystemExit with status 2).
    """
    import argparse

    ap = argparse.ArgumentParser(description="Median-by-product-type baseline.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("baseline", help="write a baseline submission CSV")
    p.add_argument("train")
    p.add_argument("test")
    p.add_argument("out")
    p = sub.add_parser("score", help="score the baseline on a labelled file")
    p.add_argument("train")
    p.add_argument("labelled")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "baseline":
            write_median_by_type_submission(args.train, args.test, args.out)
            print(f"wrote {args.out}")
        else:
            print(f"baseline score: {baseline_score(args.train, args.labelled):.2f}")
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        raise SystemExit(main())
    demo = [
        {"PRODUCT_TYPE_ID": "1", "PRODUCT_LENGTH": "10"},
        {"PRODUCT_TYPE_ID": "2", "PRODUCT_LENGTH": "20"},
        {"PRODUCT_TYPE_ID": "1", "PRODUCT_LENGTH": "12"},
        {"PRODUCT_TYPE_ID": "2", "PRODUCT_LENGTH": "22"},
        {"PRODUCT_TYPE_ID": "3", "PRODUCT_LENGTH": "30"},
        {"PRODUCT_TYPE_ID": "3", "PRODUCT_LENGTH": "31"},
    ]
    kept = trim_percentiles(demo)
    truths = [float(r[TARGET]) for r in kept]
    print(f"kept {len(kept)} of {len(demo)} rows")
    print(f"score of predicting the truth = {challenge_score(truths, truths):.2f}")
