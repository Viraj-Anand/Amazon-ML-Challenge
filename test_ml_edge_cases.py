"""Edge-case tests for ml_challenge (stdlib only, so they run without ML libraries)."""
import math

import pytest

import ml_challenge as mc


# ---------------------------------------------------------------------------
# Percentiles and outliers
# ---------------------------------------------------------------------------

def test_edge_percentile_single_element_all_q():
    for q in (0, 25, 50, 75, 100):
        assert mc._percentile([5.0], q) == 5.0


def test_edge_percentile_endpoints_are_min_and_max():
    vals = [1.0, 2.0, 3.0, 10.0]
    assert mc._percentile(vals, 0) == 1.0
    assert mc._percentile(vals, 100) == 10.0


def test_edge_percentile_rejects_q_out_of_range():
    with pytest.raises(ValueError):
        mc._percentile([1.0, 2.0], -1)
    with pytest.raises(ValueError):
        mc._percentile([1.0, 2.0], 101)


def test_edge_iqr_single_value_has_no_outliers():
    # IQR is 0, so both fences equal the value and nothing lies strictly outside.
    assert mc.detect_outliers_iqr([5.0]) == []
    assert mc.remove_outliers_iqr([5.0]) == [5.0]


def test_edge_iqr_all_equal_values_have_no_outliers():
    assert mc.detect_outliers_iqr([7.0] * 10) == []


def test_edge_iqr_factor_zero_keeps_only_middle_half():
    vals = [1.0, 2.0, 3.0, 4.0, 5.0]
    kept = mc.remove_outliers_iqr(vals, iqr_factor=0)
    assert kept == [2.0, 3.0, 4.0]


def test_edge_iqr_rejects_non_finite_factor():
    with pytest.raises(ValueError):
        mc._iqr_bounds([1.0, 2.0, 3.0], math.inf)
    with pytest.raises(ValueError):
        mc._iqr_bounds([1.0, 2.0, 3.0], math.nan)


def test_edge_trim_all_equal_values_keeps_nothing():
    # Bounds are strict, so when lower and upper quantiles coincide nothing is kept.
    rows = [{"PRODUCT_LENGTH": "4"} for _ in range(5)]
    assert mc.trim_percentiles(rows) == []


def test_edge_trim_nan_rows_are_dropped_with_warning():
    rows = [{"PRODUCT_LENGTH": str(v)} for v in (1, 2, 3, 4, 5)]
    rows.append({"PRODUCT_LENGTH": "nan"})
    with pytest.warns(UserWarning, match="dropped 1"):
        kept = mc.trim_percentiles(rows, lower=0.0, upper=1.0)
    # With bounds 0 and 1 the extremes are excluded (strict), leaving 2, 3, 4.
    assert sorted(float(r["PRODUCT_LENGTH"]) for r in kept) == [2.0, 3.0, 4.0]


def test_edge_trim_rejects_infinite_value():
    rows = [{"PRODUCT_LENGTH": "1"}, {"PRODUCT_LENGTH": "inf"}]
    with pytest.raises(ValueError, match="index 1"):
        mc.trim_percentiles(rows)


# ---------------------------------------------------------------------------
# MAPE and challenge score
# ---------------------------------------------------------------------------

def test_edge_mape_negative_truth_uses_absolute_value():
    # |-10 - (-5)| / |-10| = 0.5
    assert mc.mape([-10.0], [-5.0]) == pytest.approx(0.5)


def test_edge_mape_zero_truth_and_zero_prediction_is_zero_error():
    assert mc.mape([0.0], [0.0]) == 0.0
    assert mc.challenge_score([0.0], [0.0]) == 100.0


def test_edge_challenge_score_clamps_at_zero():
    # MAPE of 99 (9900%) would give a negative score before clamping.
    assert mc.challenge_score([1.0], [100.0]) == 0.0


def test_edge_mape_rejects_length_mismatch_and_empty():
    with pytest.raises(ValueError):
        mc.mape([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        mc.mape([], [])


# ---------------------------------------------------------------------------
# Median baseline
# ---------------------------------------------------------------------------

def test_edge_median_even_count_averages_middle_two():
    train = [
        {"PRODUCT_TYPE_ID": "1", "PRODUCT_LENGTH": "10"},
        {"PRODUCT_TYPE_ID": "1", "PRODUCT_LENGTH": "20"},
    ]
    test = [{"PRODUCT_TYPE_ID": "1"}]
    assert mc.median_by_type_predictions(train, test) == [15.0]


def test_edge_median_unseen_type_falls_back_to_overall_median():
    train = [
        {"PRODUCT_TYPE_ID": "1", "PRODUCT_LENGTH": "10"},
        {"PRODUCT_TYPE_ID": "2", "PRODUCT_LENGTH": "30"},
        {"PRODUCT_TYPE_ID": "2", "PRODUCT_LENGTH": "50"},
    ]
    test = [{"PRODUCT_TYPE_ID": "99"}]
    # overall median of 10, 30, 50 is 30
    assert mc.median_by_type_predictions(train, test) == [30.0]


def test_edge_missing_types_empty_train_lists_every_test_type():
    test = [{"PRODUCT_TYPE_ID": "b"}, {"PRODUCT_TYPE_ID": "a"}, {"PRODUCT_TYPE_ID": "a"}]
    assert mc.product_types_missing_from_train([], test) == ["a", "b"]


def test_edge_missing_types_whitespace_only_type_matches_blank():
    train = [{"PRODUCT_TYPE_ID": "   "}]
    test = [{"PRODUCT_TYPE_ID": ""}]
    assert mc.product_types_missing_from_train(train, test) == []


# ---------------------------------------------------------------------------
# Submission CSV
# ---------------------------------------------------------------------------

def test_edge_submission_ids_with_commas_round_trip(tmp_path):
    path = tmp_path / "sub.csv"
    mc.save_submission(str(path), ["a,b", 'say "hi"'], [1.5, 2.5])
    rows = mc.load_submission(str(path))
    assert [r["PRODUCT_ID"] for r in rows] == ["a,b", 'say "hi"']
    assert [float(r["PRODUCT_LENGTH"]) for r in rows] == [1.5, 2.5]


def test_edge_save_submission_rejects_bad_input_without_writing(tmp_path):
    path = tmp_path / "sub.csv"
    cases = [
        (["1", "2"], [1.0]),          # length mismatch
        (["1", "1"], [1.0, 2.0]),     # duplicate id
        (["1", "  "], [1.0, 2.0]),    # blank id
        (["1", "2"], [1.0, math.nan]),  # NaN prediction
        (["1", "2"], [1.0, "oops"]),  # non-numeric prediction
    ]
    for ids, preds in cases:
        with pytest.raises(ValueError):
            mc.save_submission(str(path), ids, preds)
    assert not path.exists()


def test_edge_header_only_test_file_gives_header_only_submission(tmp_path):
    train = tmp_path / "train.csv"
    test = tmp_path / "test.csv"
    out = tmp_path / "out" / "sub.csv"
    train.write_text("PRODUCT_ID,PRODUCT_TYPE_ID,PRODUCT_LENGTH\n1,A,10\n", encoding="utf-8")
    test.write_text("PRODUCT_ID,PRODUCT_TYPE_ID\n", encoding="utf-8")
    mc.write_median_by_type_submission(str(train), str(test), str(out))
    assert out.read_text(encoding="utf-8").splitlines() == ["PRODUCT_ID,PRODUCT_LENGTH"]
    assert mc.load_submission(str(out)) == []


def test_edge_header_only_test_file_missing_id_column_is_rejected(tmp_path):
    train = tmp_path / "train.csv"
    test = tmp_path / "test.csv"
    out = tmp_path / "sub.csv"
    train.write_text("PRODUCT_ID,PRODUCT_TYPE_ID,PRODUCT_LENGTH\n1,A,10\n", encoding="utf-8")
    test.write_text("SKU,TYPE\n", encoding="utf-8")
    with pytest.raises(ValueError, match="PRODUCT_ID"):
        mc.write_median_by_type_submission(str(train), str(test), str(out))
    assert not out.exists()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def test_edge_cli_no_subcommand_exits_with_status_2():
    with pytest.raises(SystemExit) as exc:
        mc.main([])
    assert exc.value.code == 2


def test_edge_cli_unknown_subcommand_exits_with_status_2():
    with pytest.raises(SystemExit) as exc:
        mc.main(["bogus"])
    assert exc.value.code == 2


# ---------------------------------------------------------------------------
# Ragged CSV rows (fewer or more fields than the header)
# ---------------------------------------------------------------------------

def test_edge_short_row_is_rejected_with_line_number(tmp_path):
    path = tmp_path / "test.csv"
    path.write_text("PRODUCT_ID,PRODUCT_TYPE_ID\n7,A\n8\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"line 3: has fewer fields than the header \(2\)"):
        mc.load_rows(str(path))


def test_edge_long_row_is_rejected_with_line_number(tmp_path):
    path = tmp_path / "test.csv"
    path.write_text("PRODUCT_ID,PRODUCT_TYPE_ID\n7,A,extra\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"line 2: has more fields than the header \(2\)"):
        mc.load_rows(str(path))


def test_edge_ragged_train_file_fails_before_any_output(tmp_path):
    train = tmp_path / "train.csv"
    test = tmp_path / "test.csv"
    out = tmp_path / "sub.csv"
    train.write_text("PRODUCT_ID,PRODUCT_TYPE_ID,PRODUCT_LENGTH\n1,A\n", encoding="utf-8")
    test.write_text("PRODUCT_ID,PRODUCT_TYPE_ID\n7,A\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 2"):
        mc.write_median_by_type_submission(str(train), str(test), str(out))
    assert not out.exists()


def test_edge_well_formed_file_with_blank_lines_still_loads(tmp_path):
    path = tmp_path / "test.csv"
    path.write_text("PRODUCT_ID,PRODUCT_TYPE_ID\n7,A\n\n8,B\n", encoding="utf-8")
    rows = mc.load_rows(str(path))
    assert rows == [
        {"PRODUCT_ID": "7", "PRODUCT_TYPE_ID": "A"},
        {"PRODUCT_ID": "8", "PRODUCT_TYPE_ID": "B"},
    ]


def test_edge_save_submission_rejects_none_id_without_writing(tmp_path):
    out = tmp_path / "sub.csv"
    with pytest.raises(ValueError, match="is None"):
        mc.save_submission(str(out), [None], [1.0])
    assert not out.exists()


@pytest.mark.parametrize(
    "y_true,y_pred",
    [([1.0, None], [1.0, 2.0]), ([1.0, 2.0], [1.0, None]), ([1.0, "abc"], [1.0, 2.0])],
)
def test_mape_non_numeric_value_raises_value_error_with_index(y_true, y_pred):
    # Regression: a None or non-numeric entry escaped as a bare TypeError from float()
    # (or a ValueError with no index). It must name the index, as the docstring promises.
    with pytest.raises(ValueError, match="index 1"):
        mc.mape(y_true, y_pred)
    with pytest.raises(ValueError, match="index 1"):
        mc.challenge_score(y_true, y_pred)
