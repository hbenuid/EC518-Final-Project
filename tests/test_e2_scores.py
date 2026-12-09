"""E2's scores (simgap.analysis.e2_scores): the exact Wilcoxon test, rounds, and methods compared per target. No data:
scores are made up here."""

import math

import pytest

from simgap.analysis import e2_scores as E


def score(method: str, run: str, real: float, session="s1", rnd=1) -> E.Score:
    return E.Score(session, f"e2_pose_{method}_{run}_r{rnd}", method, run, enc_mm=20.0, real_mm=real, spread_mm=1.0,
                   tip_frames=240 if math.isfinite(real) else 0)


def test_the_exact_wilcoxon_test_matches_its_table():
    """n = 7, all one way: 2 of 128 sign patterns are that extreme (p = 0.0156). Lab 2's nominal + delta against
    nominal (6 of 7 closer) gives scipy's 0.047."""
    assert E.wilcoxon_exact([1, 2, 3, 4, 5, 6, 7], [2, 4, 6, 8, 10, 12, 14]) == pytest.approx(2 / 128)
    a = [54.1, 25.3, 31.9, 61.7, 39.8, 38.7, 41.8]
    b = [73.6, 65.8, 57.1, 63.5, 52.0, 72.6, 32.9]
    assert E.wilcoxon_exact(a, b) == pytest.approx(0.046875)
    assert E.wilcoxon_exact([1.0, 2.0], [1.0, 2.0]) == 1.0   # no differences
    assert E.wilcoxon_exact([1, 2, 3], [2, 1, 4]) == pytest.approx(1.0)


def test_rounds_follow_the_sessions_and_their_repeats():
    scores = [score("dr", "test-01", 50, "s1", 1), score("dr", "test-02", 60, "s1", 1),
              score("dr", "test-01", 40, "s2", 1), score("dr", "test-01", 45, "s2", 2),
              score("nominal", "test-01", 70, "s1", 1)]
    assert [[s.trial for s in r] for r in E.rounds(scores, "dr")] == [
        ["e2_pose_dr_test-01_r1", "e2_pose_dr_test-02_r1"], ["e2_pose_dr_test-01_r1"], ["e2_pose_dr_test-01_r2"]]
    assert E.per_target(scores, "dr") == {"test-01": 45.0, "test-02": 60.0}


def test_methods_are_compared_on_the_targets_both_scored():
    """A target OptiTrack never saw (nan) drops out of the method's targets, so out of the comparison."""
    scores = [score("a", "test-01", 10), score("a", "test-02", 20), score("a", "test-03", float("nan")),
              score("b", "test-01", 30), score("b", "test-02", 15), score("b", "test-03", 40)]
    c = E.compare(scores, "a", "b")
    assert c.targets == ["test-01", "test-02"] and c.a_better == 1
    assert c.mean_a_mm == pytest.approx(15.0) and c.mean_b_mm == pytest.approx(22.5)


def test_only_test_trials_by_a_known_method_are_scored(tmp_path):
    """Finished, unstopped test trials; not rest, sync, training runs or stopped ones."""
    import json

    for name, stopped in (("e2_pose_dr_test-01_r1", None), ("e2_pose_dr_test-04_r1_stopped", "power"),
                          ("e2_pose_dr_train-1_r1", None), ("rest_r1", None), ("e2_pose_first_test-01_r1", None),
                          ("e2_pose_dr_test-02_r1", "stray")):
        (tmp_path / name).mkdir()
        (tmp_path / name / "meta.json").write_text(json.dumps({"stopped": stopped, "finished_at": "x"}))
    assert E.scored_trials(tmp_path) == ["e2_pose_dr_test-01_r1"]
