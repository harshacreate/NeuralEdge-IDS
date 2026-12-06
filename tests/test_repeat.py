import pytest
from experiments.repeat import summarize

def test_summary_reports_variation():
    result = summarize([0.2, 0.4, 0.6])
    assert result["mean"] == pytest.approx(0.4)
    assert result["sample_std"] == pytest.approx(0.2)
    assert result["min"] == 0.2
    assert result["max"] == 0.6

def test_summary_requires_multiple_runs():
    with pytest.raises(ValueError):
        summarize([0.5])
