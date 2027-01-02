"""Stdlib-only tests for ml_challenge.py.

These tests need no numpy, pandas, scikit-learn or TensorFlow. The tests that
do need those packages live in test_ml_heavy.py and are skipped when they are
missing.
"""

import math

import pytest

import ml_challenge as mc


SAMPLE_CSV = (
    "PRODUCT_ID,TITLE,BULLET_POINTS,DESCRIPTION,PRODUCT_TYPE_ID,PRODUCT_LENGTH\n"
    "1,a,x,d1,10,100.0\n"
    "2,b,y,d2,20,200.0\n"
    "3,c,z,d3,10,110.0\n"
    "4,d,w,d4,20,210.0\n"
    "5,e,v,d5,10,105.0\n"
)


# ---------------------------------------------------------------------------
# _percentile / outliers
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("q, expected", [(0, 1.0), (25, 1.75), (50, 2.5), (75, 3.25), (100, 4.0)])
def test_percentile_matches_numpy_linear_interpolation(q, expected):
    assert mc._percentile([1.0, 2.0, 3.0, 4.0], q) == pytest.approx(expected)


def test_percentile_empty_raises():
    with pytest.raises(ValueError):
        mc._percentile([], 50)


def test_percentile_out_of_range_raises():
    with pytest.raises(ValueError):
        mc._percentile([1.0, 2.0], 101)


def test_detect_outliers_iqr_finds_extreme_value():
    assert mc.detect_outliers_iqr([1.0, 2.0, 3.0, 4.0, 100.0]) == [100.0]


def test_remove_outliers_iqr_drops_extreme_value():
    cleaned = mc.remove_outliers_iqr([1.0, 2.0, 3.0, 4.0, 100.0])
    assert 100.0 not in cleaned
    assert cleaned == [1.0, 2.0, 3.0, 4.0]


def test_outliers_accept_numeric_strings_like_the_validation_does():
    # _iqr_bounds converts each value with float(), so numeric strings pass validation.
    # The filters must then compare the converted numbers, not the raw strings.
    data = ["1", "2", "3", "4", "100"]
    assert mc.detect_outliers_iqr(data) == [100.0]
    assert mc.remove_outliers_iqr(data) == [1.0, 2.0, 3.0, 4.0]


def test_detect_and_remove_are_complementary():
    data = [1.0, 2.0, 3.0, 4.0, 5.0, 50.0, -40.0]
    outliers = mc.detect_outliers_iqr(data)
    kept = mc.remove_outliers_iqr(data)
    assert sorted(outliers + kept) == sorted(data)


def test_outliers_empty_input_raises():
    with pytest.raises(ValueError):
        mc.detect_outliers_iqr([])
    with pytest.raises(ValueError):
        mc.remove_outliers_iqr([])


def test_outliers_negative_factor_raises():
    with pytest.raises(ValueError):
        mc.detect_outliers_iqr([1.0, 2.0], iqr_factor=-1)


# Regression: a NaN factor made every fence NaN, so all values were silently dropped (returned []).
def test_outliers_nan_factor_raises_instead_of_dropping_everything():
    with pytest.raises(ValueError):
        mc.remove_outliers_iqr([1.0, 2.0, 3.0], iqr_factor=float("nan"))
    with pytest.raises(ValueError):
        mc.detect_outliers_iqr([1.0, 2.0, 3.0], iqr_factor=float("nan"))


# Regression: an infinite factor with zero IQR gave inf * 0 = NaN fences, so all values were dropped.
def test_outliers_infinite_factor_raises_with_zero_iqr():
    with pytest.raises(ValueError):
        mc.remove_outliers_iqr([2.0, 2.0, 2.0], iqr_factor=float("inf"))
    with pytest.raises(ValueError):
        mc.detect_outliers_iqr([2.0, 2.0, 2.0], iqr_factor=float("inf"))


def test_outliers_zero_factor_flags_values_outside_quartiles():
    # With factor 0 the fences are Q1 and Q3, so the middle values are kept.
    assert mc.remove_outliers_iqr([1.0, 2.0, 3.0, 4.0, 5.0], iqr_factor=0) == [2.0, 3.0, 4.0]


# ---------------------------------------------------------------------------
# trim_percentiles
# ---------------------------------------------------------------------------

def _rows(lengths):
    return [{"PRODUCT_TYPE_ID": str(i), "PRODUCT_LENGTH": str(v)} for i, v in enumerate(lengths)]


def test_trim_percentiles_removes_extremes():
    rows = _rows([1, 2, 3, 4, 5, 6, 7, 8, 9, 1000])
    trimmed = mc.trim_percentiles(rows, lower=0.1, upper=0.9)
    lengths = [float(r["PRODUCT_LENGTH"]) for r in trimmed]
    assert len(trimmed) < len(rows)
    assert 1000.0 not in lengths
    assert 1.0 not in lengths


def test_trim_percentiles_keeps_rows_strictly_inside_bounds():
    rows = _rows([10.0, 20.0, 30.0])
    trimmed = mc.trim_percentiles(rows)
    # 10th percentile is 12.0 and 90th is 28.0, so only 20.0 is strictly inside.
    assert [float(r["PRODUCT_LENGTH"]) for r in trimmed] == [20.0]


def test_trim_percentiles_empty_returns_empty():
    assert mc.trim_percentiles([]) == []


def test_trim_percentiles_missing_key_raises():
    with pytest.raises(ValueError, match="PRODUCT_LENGTH"):
        mc.trim_percentiles([{"PRODUCT_TYPE_ID": "1"}])


@pytest.mark.parametrize("lower, upper", [(0.9, 0.1), (-0.1, 0.5), (0.2, 1.5), (0.5, 0.5)])
def test_trim_percentiles_invalid_bounds_raise(lower, upper):
    with pytest.raises(ValueError):
        mc.trim_percentiles(_rows([1, 2, 3]), lower=lower, upper=upper)


# ---------------------------------------------------------------------------
# challenge_score / mape
# ---------------------------------------------------------------------------

def test_challenge_score_perfect_prediction_is_100():
    assert mc.challenge_score([100.0, 200.0, 300.0], [100.0, 200.0, 300.0]) == 100.0


def test_challenge_score_known_value():
    # Errors are 10% and 20%, so MAPE is 15% and the score is 85.
    assert mc.challenge_score([100.0, 100.0], [110.0, 80.0]) == pytest.approx(85.0)


def test_challenge_score_clamped_at_zero():
    # MAPE is 99 (9900%), so the raw score is negative and must be clamped to 0.
    assert mc.challenge_score([10.0, 20.0], [1000.0, 2000.0]) == 0.0


def test_challenge_score_always_in_range():
    score = mc.challenge_score([1.0, 2.0, 3.0], [0.0, 0.0, 0.0])
    assert 0.0 <= score <= 100.0


def test_challenge_score_zero_true_value_uses_eps_guard():
    score = mc.challenge_score([0.0], [0.0])
    assert score == 100.0
    assert math.isfinite(mc.challenge_score([0.0], [1.0]))


def test_challenge_score_constant_target():
    assert mc.challenge_score([5.0, 5.0, 5.0], [5.0, 5.0, 5.0]) == 100.0


def test_challenge_score_mismatched_lengths_raise():
    with pytest.raises(ValueError):
        mc.challenge_score([1.0, 2.0], [1.0])


def test_challenge_score_empty_raises():
    with pytest.raises(ValueError):
        mc.challenge_score([], [])


def test_challenge_score_bad_eps_raises():
    with pytest.raises(ValueError):
        mc.challenge_score([1.0], [1.0], eps=0)


@pytest.mark.parametrize("bad_eps", [math.inf, math.nan])
def test_mape_rejects_non_finite_eps(bad_eps):
    # eps=inf used to give MAPE 0 (score 100) for wrong predictions; eps=nan used to
    # raise ZeroDivisionError on a zero true value. Both must be a ValueError now.
    with pytest.raises(ValueError, match="eps"):
        mc.mape([0.0, 2.0], [3.0, 4.0], eps=bad_eps)


def test_mape_is_fraction():
    assert mc.mape([100.0, 100.0], [110.0, 80.0]) == pytest.approx(0.15)


# ---------------------------------------------------------------------------
# load_rows / save_submission / load_submission
# ---------------------------------------------------------------------------

def test_load_rows_reads_csv(tmp_path):
    p = tmp_path / "train.csv"
    p.write_text(SAMPLE_CSV, encoding="utf-8")
    rows = mc.load_rows(str(p))
    assert len(rows) == 5
    assert list(rows[0].keys()) == [
        "PRODUCT_ID", "TITLE", "BULLET_POINTS", "DESCRIPTION",
        "PRODUCT_TYPE_ID", "PRODUCT_LENGTH",
    ]
    assert rows[0]["PRODUCT_LENGTH"] == "100.0"


def test_load_rows_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        mc.load_rows(str(tmp_path / "does_not_exist.csv"))


def test_load_rows_empty_file_raises(tmp_path):
    p = tmp_path / "empty.csv"
    p.write_text("", encoding="utf-8")
    with pytest.raises(ValueError):
        mc.load_rows(str(p))


def test_save_and_load_submission_round_trip(tmp_path):
    p = tmp_path / "out" / "submission.csv"
    mc.save_submission(str(p), [1, 2, 3], [100.0, 200.0, 300.5])
    rows = mc.load_submission(str(p))
    assert [r["PRODUCT_ID"] for r in rows] == ["1", "2", "3"]
    assert [float(r["PRODUCT_LENGTH"]) for r in rows] == [100.0, 200.0, 300.5]


def test_save_submission_mismatched_lengths_raise(tmp_path):
    with pytest.raises(ValueError):
        mc.save_submission(str(tmp_path / "s.csv"), [1, 2], [1.0])


def test_load_submission_wrong_header_raises(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text("PRODUCT_ID,SOMETHING_ELSE\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError):
        mc.load_submission(str(p))


def test_loaders_accept_excel_bom(tmp_path):
    train = tmp_path / "train.csv"
    train.write_text(SAMPLE_CSV, encoding="utf-8-sig")
    assert "PRODUCT_ID" in mc.load_rows(str(train))[0]
    sub = tmp_path / "submission.csv"
    sub.write_text("PRODUCT_ID,PRODUCT_LENGTH\n1,2.0\n", encoding="utf-8-sig")
    assert mc.load_submission(str(sub))[0]["PRODUCT_ID"] == "1"


def test_compute_mae_matches_by_id_not_row_order(tmp_path):
    truth = tmp_path / "truth.csv"
    truth.write_text(
        "PRODUCT_ID,TITLE,PRODUCT_LENGTH\n1,a,10\n2,b,20\n3,c,30\n", encoding="utf-8"
    )
    sub = tmp_path / "sub.csv"
    # Rows are shuffled; errors are |12-10|=2, |18-20|=2, |30-30|=0 -> MAE 4/3.
    sub.write_text("PRODUCT_ID,PRODUCT_LENGTH\n3,30\n1,12\n2,18\n", encoding="utf-8")
    assert mc.compute_mae(str(sub), str(truth)) == pytest.approx(4 / 3)


def test_compute_mae_perfect_submission_is_zero(tmp_path):
    truth = tmp_path / "truth.csv"
    truth.write_text("PRODUCT_ID,PRODUCT_LENGTH\n1,10\n2,20.5\n", encoding="utf-8")
    sub = tmp_path / "sub.csv"
    mc.save_submission(str(sub), [1, 2], [10.0, 20.5])
    assert mc.compute_mae(str(sub), str(truth)) == 0.0


def test_compute_mae_mismatched_ids_raise(tmp_path):
    truth = tmp_path / "truth.csv"
    truth.write_text("PRODUCT_ID,PRODUCT_LENGTH\n1,10\n2,20\n", encoding="utf-8")
    sub = tmp_path / "sub.csv"
    sub.write_text("PRODUCT_ID,PRODUCT_LENGTH\n1,10\n9,20\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing from submission"):
        mc.compute_mae(str(sub), str(truth))


def test_compute_mae_truth_missing_target_column_raises_value_error(tmp_path):
    # A wrong file (no PRODUCT_LENGTH) must give a ValueError, not a bare KeyError.
    truth = tmp_path / "truth.csv"
    truth.write_text("PRODUCT_ID,TITLE\n1,a\n", encoding="utf-8")
    sub = tmp_path / "sub.csv"
    sub.write_text("PRODUCT_ID,PRODUCT_LENGTH\n1,10\n", encoding="utf-8")
    with pytest.raises(ValueError, match="PRODUCT_LENGTH"):
        mc.compute_mae(str(sub), str(truth))


def test_compute_mae_bad_truth_length_names_line(tmp_path):
    truth = tmp_path / "truth.csv"
    truth.write_text("PRODUCT_ID,PRODUCT_LENGTH\n1,10\n2,abc\n", encoding="utf-8")
    sub = tmp_path / "sub.csv"
    sub.write_text("PRODUCT_ID,PRODUCT_LENGTH\n1,10\n2,20\n", encoding="utf-8")
    with pytest.raises(ValueError, match="truth line 3"):
        mc.compute_mae(str(sub), str(truth))


def test_compute_mae_blank_truth_id_names_line(tmp_path):
    # Regression: a blank PRODUCT_ID in the truth used to be accepted and then
    # reported as a misleading "missing from submission (e.g. [''])" error.
    truth = tmp_path / "truth.csv"
    truth.write_text("PRODUCT_ID,PRODUCT_LENGTH\n1,10\n,20\n", encoding="utf-8")
    sub = tmp_path / "sub.csv"
    sub.write_text("PRODUCT_ID,PRODUCT_LENGTH\n1,10\n", encoding="utf-8")
    with pytest.raises(ValueError, match="truth line 3: blank PRODUCT_ID"):
        mc.compute_mae(str(sub), str(truth))


def test_error_line_numbers_count_blank_lines(tmp_path):
    # csv skips the blank line, but the file still has it, so the bad row is on line 4.
    sub = tmp_path / "sub.csv"
    sub.write_text("PRODUCT_ID,PRODUCT_LENGTH\n1,2\n\n2,abc\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 4"):
        mc.load_submission(str(sub))

    truth = tmp_path / "truth.csv"
    truth.write_text("PRODUCT_ID,PRODUCT_LENGTH\n1,2\n\n2,abc\n", encoding="utf-8")
    good_sub = tmp_path / "good.csv"
    good_sub.write_text("PRODUCT_ID,PRODUCT_LENGTH\n1,2\n2,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="truth line 4"):
        mc.compute_mae(str(good_sub), str(truth))


def test_compute_mae_empty_submission_raises(tmp_path):
    truth = tmp_path / "truth.csv"
    truth.write_text("PRODUCT_ID,PRODUCT_LENGTH\n", encoding="utf-8")
    sub = tmp_path / "sub.csv"
    sub.write_text("PRODUCT_ID,PRODUCT_LENGTH\n", encoding="utf-8")
    with pytest.raises(ValueError):
        mc.compute_mae(str(sub), str(truth))


def test_load_submission_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        mc.load_submission(str(tmp_path / "nope.csv"))


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), "abc", None])
def test_save_submission_rejects_non_finite_before_writing(tmp_path, bad):
    p = tmp_path / "s.csv"
    with pytest.raises(ValueError, match="index 1"):
        mc.save_submission(str(p), [1, 2], [1.0, bad])
    assert not p.exists()


@pytest.mark.parametrize("body, line", [
    ("1,2\n2,\n", 3), ("1,2\n2,abc\n", 3), ("1,2\n2,nan\n", 3), ("1,2\n2,inf\n", 3),
    ("1,2\n2\n", 3),            # short row
    ("1,2\n ,3\n", 3),          # blank id
    ("1,2\n2,3\n1,4\n", 4),     # duplicate id
])
def test_load_submission_names_the_bad_line(tmp_path, body, line):
    p = tmp_path / "s.csv"
    p.write_text("PRODUCT_ID,PRODUCT_LENGTH\n" + body, encoding="utf-8")
    with pytest.raises(ValueError, match=f"line {line}"):
        mc.load_submission(str(p))


def test_evaluate_model_uses_challenge_score():
    pytest.importorskip("numpy")

    class Fake:
        def predict(self, X):
            return [[9.0], [22.0], [100.0]]

    y = [10.0, 20.0, 1.0]
    mae, mape_val, score = mc.evaluate_model(Fake(), None, y)
    pred = [9.0, 22.0, 100.0]
    assert mae == pytest.approx((1 + 2 + 99) / 3)
    assert mape_val == pytest.approx(mc.mape(y, pred))
    assert score == mc.challenge_score(y, pred) == 0.0


# ---------------------------------------------------------------------------
# Median-by-type baseline
# ---------------------------------------------------------------------------

def _typed_rows(pairs):
    return [
        {"PRODUCT_ID": str(i), "PRODUCT_TYPE_ID": t, "PRODUCT_LENGTH": str(v)}
        for i, (t, v) in enumerate(pairs)
    ]


def test_median_by_type_uses_per_type_median():
    train = _typed_rows([("1", 10), ("1", 30), ("1", 20), ("2", 100), ("2", 300)])
    test = [{"PRODUCT_ID": "a", "PRODUCT_TYPE_ID": "1"}, {"PRODUCT_ID": "b", "PRODUCT_TYPE_ID": "2"}]
    assert mc.median_by_type_predictions(train, test) == [20.0, 200.0]


def test_median_by_type_unseen_type_uses_overall_median():
    train = _typed_rows([("1", 10), ("2", 20), ("2", 30), ("3", 100)])
    # Overall median of [10, 20, 30, 100] is 25.
    test = [{"PRODUCT_ID": "a", "PRODUCT_TYPE_ID": "99"}]
    assert mc.median_by_type_predictions(train, test) == [25.0]


def test_median_by_type_ignores_test_length_column():
    train = _typed_rows([("1", 10), ("1", 20), ("1", 30)])
    test = [{"PRODUCT_ID": "a", "PRODUCT_TYPE_ID": "1", "PRODUCT_LENGTH": "999"}]
    assert mc.median_by_type_predictions(train, test) == [20.0]


def test_median_by_type_empty_test_gives_empty_predictions():
    assert mc.median_by_type_predictions(_typed_rows([("1", 10)]), []) == []


def test_median_by_type_empty_train_raises():
    with pytest.raises(ValueError):
        mc.median_by_type_predictions([], [{"PRODUCT_ID": "a", "PRODUCT_TYPE_ID": "1"}])


def test_median_by_type_bad_train_length_raises_naming_index():
    train = _typed_rows([("1", 10), ("1", "abc")])
    with pytest.raises(ValueError, match="index 1"):
        mc.median_by_type_predictions(train, [])


def test_median_by_type_nan_train_length_raises():
    train = _typed_rows([("1", 10), ("1", "nan")])
    with pytest.raises(ValueError, match="not finite"):
        mc.median_by_type_predictions(train, [])


def test_median_by_type_test_row_missing_type_raises():
    with pytest.raises(ValueError, match="PRODUCT_TYPE_ID"):
        mc.median_by_type_predictions(_typed_rows([("1", 10)]), [{"PRODUCT_ID": "a"}])


def test_write_median_by_type_submission_round_trip(tmp_path):
    train = tmp_path / "train.csv"
    train.write_text(
        "PRODUCT_ID,PRODUCT_TYPE_ID,PRODUCT_LENGTH\n1,10,100\n2,10,300\n3,20,50\n",
        encoding="utf-8",
    )
    test = tmp_path / "test.csv"
    test.write_text("PRODUCT_ID,PRODUCT_TYPE_ID\n7,10\n8,20\n9,30\n", encoding="utf-8")
    out = tmp_path / "out" / "submission.csv"

    mc.write_median_by_type_submission(str(train), str(test), str(out))

    rows = mc.load_submission(str(out))
    assert [r["PRODUCT_ID"] for r in rows] == ["7", "8", "9"]
    # Type 10 -> median(100, 300) = 200; type 20 -> 50; unseen type 30 -> overall median(100, 300, 50) = 100.
    assert [float(r["PRODUCT_LENGTH"]) for r in rows] == [200.0, 50.0, 100.0]
    assert out.read_text(encoding="utf-8").splitlines()[0] == "PRODUCT_ID,PRODUCT_LENGTH"


def test_product_types_missing_from_train_lists_unseen_types_sorted():
    train = _typed_rows([("1", 10), ("2", 20)])
    test = [
        {"PRODUCT_ID": "a", "PRODUCT_TYPE_ID": "9"},
        {"PRODUCT_ID": "b", "PRODUCT_TYPE_ID": "1"},
        {"PRODUCT_ID": "c", "PRODUCT_TYPE_ID": "5"},
        {"PRODUCT_ID": "d", "PRODUCT_TYPE_ID": "9"},
    ]
    assert mc.product_types_missing_from_train(train, test) == ["5", "9"]


def test_product_types_missing_from_train_none_missing():
    train = _typed_rows([("1", 10), ("2", 20)])
    test = [{"PRODUCT_ID": "a", "PRODUCT_TYPE_ID": "2"}]
    assert mc.product_types_missing_from_train(train, test) == []


def test_product_types_missing_from_train_ignores_train_only_types():
    train = _typed_rows([("1", 10), ("7", 70)])
    test = [{"PRODUCT_ID": "a", "PRODUCT_TYPE_ID": "1"}]
    assert mc.product_types_missing_from_train(train, test) == []


def test_product_types_missing_from_train_strips_whitespace():
    train = [{"PRODUCT_ID": "1", "PRODUCT_TYPE_ID": " 1 ", "PRODUCT_LENGTH": "10"}]
    test = [{"PRODUCT_ID": "a", "PRODUCT_TYPE_ID": "1"}, {"PRODUCT_ID": "b", "PRODUCT_TYPE_ID": "  3"}]
    assert mc.product_types_missing_from_train(train, test) == ["3"]


def test_product_types_missing_from_train_empty_train_lists_all_test_types():
    test = [{"PRODUCT_ID": "a", "PRODUCT_TYPE_ID": "2"}, {"PRODUCT_ID": "b", "PRODUCT_TYPE_ID": "1"}]
    assert mc.product_types_missing_from_train([], test) == ["1", "2"]


def test_product_types_missing_from_train_empty_test_gives_empty():
    assert mc.product_types_missing_from_train(_typed_rows([("1", 10)]), []) == []


def test_product_types_missing_from_train_row_without_type_raises():
    with pytest.raises(ValueError, match="test row at index 1"):
        mc.product_types_missing_from_train(
            _typed_rows([("1", 10)]),
            [{"PRODUCT_ID": "a", "PRODUCT_TYPE_ID": "1"}, {"PRODUCT_ID": "b"}],
        )
    with pytest.raises(ValueError, match="train row at index 0"):
        mc.product_types_missing_from_train([{"PRODUCT_ID": "x"}], [])


def test_write_median_by_type_submission_requires_id_column(tmp_path):
    train = tmp_path / "train.csv"
    train.write_text("PRODUCT_ID,PRODUCT_TYPE_ID,PRODUCT_LENGTH\n1,10,100\n", encoding="utf-8")
    test = tmp_path / "test.csv"
    test.write_text("PRODUCT_TYPE_ID\n10\n", encoding="utf-8")
    out = tmp_path / "s.csv"
    with pytest.raises(ValueError, match="PRODUCT_ID"):
        mc.write_median_by_type_submission(str(train), str(test), str(out))
    assert not out.exists()


# ---------------------------------------------------------------------------
# Module contract
# ---------------------------------------------------------------------------

HEAVY = {"numpy", "pandas", "sklearn", "tensorflow"}


def test_no_heavy_imports_at_module_level():
    # The core module must stay importable without the ML stack, so heavy
    # imports may only appear inside function bodies.
    import ast
    import inspect

    tree = ast.parse(inspect.getsource(mc))
    top_level = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            top_level += [a.name.split(".")[0] for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_level.append(node.module.split(".")[0])
    assert HEAVY.isdisjoint(top_level), f"heavy imports at module level: {HEAVY & set(top_level)}"


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), "nan"])
def test_mape_rejects_non_finite_naming_index(bad):
    with pytest.raises(ValueError, match="index 1"):
        mc.mape([1.0, bad], [1.0, 1.0])


@pytest.mark.parametrize("bad", ["inf", "-inf"])
def test_trim_percentiles_rejects_infinite_value_naming_row(bad):
    # Regression: an infinite length made the quantiles NaN or inf, so trim_percentiles
    # silently returned [] or kept the wrong rows. It must refuse, as the other helpers do.
    with pytest.raises(ValueError, match=r"index 4.*not finite"):
        mc.trim_percentiles(_rows([1, 2, 3, 4, bad]))


def test_trim_percentiles_names_bad_row_and_drops_nan_with_warning():
    with pytest.raises(ValueError, match=r"index 1.*'abc'"):
        mc.trim_percentiles(_rows([10, "abc", 30]))
    with pytest.warns(UserWarning, match="dropped 1"):
        kept = mc.trim_percentiles(_rows([10, "nan", 20, 30, 40]), lower=0.25, upper=0.75)
    assert [float(r["PRODUCT_LENGTH"]) for r in kept] == [20.0, 30.0]


def test_save_submission_rejects_duplicate_id(tmp_path):
    out = tmp_path / "s.csv"
    with pytest.raises(ValueError, match="duplicate"):
        mc.save_submission(str(out), ["a", " a "], [1.0, 2.0])
    assert not out.exists()


@pytest.mark.parametrize("blank", ["", "   "])
def test_save_submission_rejects_blank_id_before_writing(tmp_path, blank):
    # Regression: save_submission used to write a blank PRODUCT_ID row that
    # load_submission then rejected. It must refuse before writing anything.
    out = tmp_path / "s.csv"
    with pytest.raises(ValueError, match="index 1"):
        mc.save_submission(str(out), ["2", blank], [1.0, 2.0])
    assert not out.exists()


def test_iqr_rejects_non_finite():
    for bad in (float("nan"), float("inf")):
        with pytest.raises(ValueError):
            mc.detect_outliers_iqr([1, 2, 3, bad])


# ---------------------------------------------------------------------------
# predict: empty-input regression
# ---------------------------------------------------------------------------

class _ExplodingScaler:
    def transform(self, X):
        raise AssertionError("scaler.transform must not be called on empty input")


class _ExplodingModel:
    def predict(self, X):
        raise AssertionError("model.predict must not be called on empty input")


@pytest.mark.parametrize("empty", [[], ()])
def test_predict_rejects_empty_input(empty):
    # Regression: predict passed empty X straight to scaler.transform, which fails
    # with an unclear sklearn error. It must refuse before touching the scaler or model.
    with pytest.raises(ValueError, match="at least one row"):
        mc.predict(_ExplodingModel(), _ExplodingScaler(), empty)


def test_cli_baseline_and_score(tmp_path, capsys):
    import ml_challenge as m

    train = tmp_path / "train.csv"
    train.write_text("PRODUCT_ID,PRODUCT_TYPE_ID,PRODUCT_LENGTH\n1,7,10\n2,7,10\n3,8,20\n")
    test = tmp_path / "test.csv"
    test.write_text("PRODUCT_ID,PRODUCT_TYPE_ID\n9,7\n")
    out = tmp_path / "sub.csv"
    assert m.main(["baseline", str(train), str(test), str(out)]) == 0
    assert "9" in out.read_text() and "10" in out.read_text()
    assert m.main(["score", str(train), str(train)]) == 0
    assert "baseline score: 100.00" in capsys.readouterr().out
