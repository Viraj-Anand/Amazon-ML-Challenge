"""Tests for clear error reporting in the ml_challenge command line and baseline_score."""
import pytest

import ml_challenge as m

TRAIN_HEADER = "PRODUCT_ID,PRODUCT_TYPE_ID,PRODUCT_LENGTH\n"


def _write(path, text):
    path.write_text(text, encoding="utf-8")
    return str(path)


@pytest.fixture
def train(tmp_path):
    return _write(
        tmp_path / "train.csv",
        TRAIN_HEADER + "1,A,10\n2,A,20\n3,B,30\n",
    )


def test_cli_missing_train_file_prints_error_not_traceback(tmp_path, capsys):
    missing = str(tmp_path / "nope.csv")
    labelled = _write(tmp_path / "l.csv", TRAIN_HEADER + "4,A,15\n")
    assert m.main(["score", missing, labelled]) == 1
    err = capsys.readouterr().err
    assert err.startswith("error:")
    assert "nope.csv" in err
    assert "Traceback" not in err


def test_cli_baseline_missing_test_file_returns_1(tmp_path, train, capsys):
    out = tmp_path / "out.csv"
    assert m.main(["baseline", train, str(tmp_path / "missing.csv"), str(out)]) == 1
    assert "error:" in capsys.readouterr().err
    assert not out.exists()


def test_cli_score_without_target_column_names_the_column(tmp_path, train, capsys):
    labelled = _write(tmp_path / "l.csv", "PRODUCT_ID,PRODUCT_TYPE_ID\n4,A\n")
    assert m.main(["score", train, labelled]) == 1
    err = capsys.readouterr().err
    assert "PRODUCT_LENGTH" in err
    assert "Traceback" not in err


def test_cli_score_header_only_labelled_file_is_an_error(tmp_path, train, capsys):
    labelled = _write(tmp_path / "l.csv", "PRODUCT_ID,PRODUCT_TYPE_ID,PRODUCT_LENGTH\n")
    assert m.main(["score", train, labelled]) == 1
    assert "error:" in capsys.readouterr().err


def test_cli_score_non_numeric_target_names_the_row(tmp_path, train, capsys):
    labelled = _write(
        tmp_path / "l.csv",
        TRAIN_HEADER + "4,A,15\n5,A,abc\n",
    )
    assert m.main(["score", train, labelled]) == 1
    err = capsys.readouterr().err
    assert "row at index 1" in err
    assert "'abc'" in err


def test_cli_empty_train_file_is_an_error(tmp_path, capsys):
    empty = _write(tmp_path / "empty.csv", "")
    labelled = _write(tmp_path / "l.csv", TRAIN_HEADER + "4,A,15\n")
    assert m.main(["score", empty, labelled]) == 1
    assert "error:" in capsys.readouterr().err


def test_cli_success_still_returns_0(tmp_path, train, capsys):
    labelled = _write(tmp_path / "l.csv", TRAIN_HEADER + "4,A,15\n")
    assert m.main(["score", train, labelled]) == 0
    assert "baseline score:" in capsys.readouterr().out


def test_baseline_score_raises_value_error_for_missing_target(tmp_path, train):
    labelled = _write(tmp_path / "l.csv", "PRODUCT_ID,PRODUCT_TYPE_ID\n4,A\n")
    with pytest.raises(ValueError, match="must contain PRODUCT_LENGTH"):
        m.baseline_score(train, labelled)


def test_baseline_score_perfect_when_labels_match_type_median(tmp_path, train):
    # Type A median is 15, type B median is 30; labels equal those medians.
    labelled = _write(tmp_path / "l.csv", TRAIN_HEADER + "4,A,15\n5,B,30\n")
    assert m.baseline_score(train, labelled) == pytest.approx(100.0)


def test_cli_score_nan_target_names_row_and_file(tmp_path, train, capsys):
    labelled = _write(tmp_path / "l.csv", TRAIN_HEADER + "4,A,15\n5,A,nan\n")
    assert m.main(["score", train, labelled]) == 1
    err = capsys.readouterr().err
    assert "row at index 1" in err
    assert "'nan'" in err
    assert "finite" in err
    assert "l.csv" in err
    assert "value at index" not in err


def test_cli_oversized_field_is_an_error_not_a_traceback(tmp_path, train, capsys):
    # csv.Error (field over the csv field limit) is not a ValueError/OSError;
    # it must still be reported as "line N: cannot parse CSV: ..." with return 1.
    # The oversized field is on physical line 3 (header is line 1).
    labelled = _write(
        tmp_path / "l.csv",
        TRAIN_HEADER + "4,A,15\n5,A," + "x" * 200_000 + "\n",
    )
    assert m.main(["score", train, labelled]) == 1
    err = capsys.readouterr().err
    assert err.startswith("error:")
    assert "line 3" in err
    assert "cannot parse CSV" in err
    assert "Traceback" not in err


def test_cli_score_inf_target_is_an_error(tmp_path, train, capsys):
    labelled = _write(tmp_path / "l.csv", TRAIN_HEADER + "4,A,inf\n")
    assert m.main(["score", train, labelled]) == 1
    err = capsys.readouterr().err
    assert "row at index 0" in err
    assert "Traceback" not in err


def test_baseline_score_raises_row_error_for_inf_target(tmp_path, train):
    labelled = _write(tmp_path / "l.csv", TRAIN_HEADER + "4,A,15\n5,B,-inf\n")
    with pytest.raises(ValueError, match="row at index 1: PRODUCT_LENGTH is not a finite"):
        m.baseline_score(train, labelled)
