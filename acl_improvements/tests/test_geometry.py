"""CPU-only smoke tests for phase-1 geometry. Run: python -m pytest acl_improvements/tests -q"""
import numpy as np

from acl_improvements.geometry_calibration import (
    cosine, direction_statistics, pair_bootstrap, split_half_reliability,
    sign_flip_null,
)


def test_self_inclusion_inflates_orthogonal_directions():
    # Four independent axes: each self-inclusive cosine is exactly 0.5,
    # whereas leave-one-domain-out and pairwise cosines are zero.
    d = {f"d{i}": np.tile(np.eye(4)[i], (40, 1)) for i in range(4)}
    result = direction_statistics(d)
    assert np.isclose(result["mean_self_inclusive"], 0.5)
    assert np.isclose(result["mean_lodo"], 0.0)
    assert np.isclose(result["mean_pairwise"], 0.0)


def test_identical_directions_transfer():
    d = {name: np.tile(np.array([1.0, 2.0, 0.0]), (30, 1))
         for name in ("a", "b", "c", "d")}
    result = direction_statistics(d)
    assert np.isclose(result["mean_lodo"], 1)
    assert np.isclose(result["mean_pairwise"], 1)
    assert np.isclose(result["mean_self_inclusive"], 1)


def test_bootstrap_and_reliability_are_deterministic():
    rng = np.random.default_rng(9)
    d = {name: rng.normal(size=(35, 16)) + np.arange(16) / 16
         for name in ("a", "b", "c", "d")}
    a = pair_bootstrap(d, repeats=20, seed=7)
    b = pair_bootstrap(d, repeats=20, seed=7)
    assert a == b
    reliability = split_half_reliability(d, repeats=20)
    assert len(reliability) == 4
    assert all(-1 <= v["mean"] <= 1 for v in reliability.values())


def test_label_swap_null_records_p_value():
    rng = np.random.default_rng(4)
    d = {name: rng.normal(size=(60, 8)) + np.ones(8)
         for name in ("a", "b", "c", "d")}
    result = sign_flip_null(d, repeats=50)
    assert 0 <= result["mean_lodo"]["upper_tail_p"] <= 1
