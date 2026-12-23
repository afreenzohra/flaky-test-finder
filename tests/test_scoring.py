import pytest

from services import scoring


def metrics(seq: str) -> dict:
    return scoring.compute_metrics(["PASS" if c == "P" else "FAIL" for c in seq])


def verdict(seq: str, min_runs: int = 5) -> tuple[float, str]:
    m = metrics(seq)
    score = scoring.flakiness_score(m)
    return score, scoring.classify(m, min_runs, score)


def test_compute_metrics_basic():
    m = metrics("PPFPF")
    assert (m["runs"], m["passes"], m["fails"]) == (5, 3, 2)
    assert m["pass_rate"] == 60.0 and m["fail_rate"] == 40.0
    assert m["transitions"] == 3
    assert m["flip_rate"] == 0.75
    assert m["longest_fail_streak"] == 1
    assert (m["first_status"], m["last_status"]) == ("PASS", "FAIL")


def test_compute_metrics_rejects_unknown_status():
    with pytest.raises(ValueError):
        scoring.compute_metrics(["PASS", "SKIP"])


def test_score_perfect_alternation_is_100():
    assert scoring.flakiness_score(metrics("PFPFPFPFPF")) == 100.0


def test_score_zero_when_all_pass_or_all_fail():
    assert scoring.flakiness_score(metrics("PPPPPPPP")) == 0.0
    assert scoring.flakiness_score(metrics("FFFFFFFF")) == 0.0


def test_score_zero_for_single_clean_switch():
    assert scoring.flakiness_score(metrics("PPPPPFFFFF")) == 0.0
    assert scoring.flakiness_score(metrics("FFFFFPPPPP")) == 0.0


def test_score_increases_with_instability():
    rare = scoring.flakiness_score(metrics("PPPPPPPPFPPPPPPPPPPP"))
    moderate = scoring.flakiness_score(metrics("PPFPPFPPFPPFPPFPPFPP"))
    severe = scoring.flakiness_score(metrics("PFPFPPFPFPFFPFPFPFPF"))
    assert 0 < rare < moderate < severe <= 100


@pytest.mark.parametrize("seq", ["PF" * 10, "PPPFPPPFPP", "FPFFPFFPFP", "P" * 30, "F" * 30, "PFFFFFFFFP"])
def test_score_always_within_bounds(seq):
    assert 0.0 <= scoring.flakiness_score(metrics(seq)) <= 100.0


def test_classification_stable():
    assert verdict("P" * 10)[1] == scoring.STABLE


def test_classification_highly_flaky():
    assert verdict("PFPFPFPFPF")[1] == scoring.HIGHLY_FLAKY


def test_classification_potentially_flaky_for_rare_intermittent_failure():
    score, label = verdict("PPPPPPPPFPPPPPPPPPPP")
    assert label == scoring.POTENTIALLY_FLAKY and score < scoring.HIGHLY_FLAKY_THRESHOLD


def test_consistently_failing_is_not_flaky_despite_high_failure_rate():
    m = metrics("F" * 12)
    assert m["fail_rate"] == 100.0
    assert verdict("F" * 12)[1] == scoring.CONSISTENTLY_FAILING
    assert verdict("F" * 12)[1] not in scoring.FLAKY_CLASSIFICATIONS


def test_regression_is_failing_not_flaky_and_recovery_is_stable():
    assert verdict("PPPPPPFFFFFF")[1] == scoring.CONSISTENTLY_FAILING
    assert verdict("FFFFFFPPPPPP")[1] == scoring.STABLE


def test_insufficient_data_below_min_runs():
    assert verdict("PFP", min_runs=5)[1] == scoring.INSUFFICIENT_DATA
    assert verdict("PFP", min_runs=3)[1] == scoring.POTENTIALLY_FLAKY or verdict("PFP", min_runs=3)[1] == scoring.HIGHLY_FLAKY


def test_explanations_mention_reason():
    m = metrics("F" * 8)
    assert "not flakiness" in scoring.explain(m, scoring.CONSISTENTLY_FAILING, 0)
    m = metrics("PF")
    assert "at least" in scoring.explain(m, scoring.INSUFFICIENT_DATA, 0)
