import pytest
from experiments.repeat import paired_differences

def test_paired_difference_preserves_matching_runs():
    runs = [{"result": {"centralized": {"under_drift": {"f1": a}},
                       "federated": {"under_drift": {"f1": b}}}}
            for a, b in [(0.8, 0.9), (0.7, 0.6)]]
    result = paired_differences(runs, "under_drift", "f1")
    assert result["mean"] == pytest.approx(0)
    assert result["sample_std"] == pytest.approx(2 ** 0.5 * 0.1)
