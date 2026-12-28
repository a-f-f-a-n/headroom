from types import SimpleNamespace

import pytest

from headroom.schedulers.survival import SurvivalEstimator, residual_table


def test_risk_set_includes_same_time_censors():
    assert residual_table([(2, False), (2, True), (4, False)]) == pytest.approx(
        [10 / 3, 7 / 3, 2, 1]
    )
    assert residual_table([(2, True), (4, True)]) == pytest.approx([4, 3, 2, 1])
    with pytest.raises(ValueError):
        residual_table([])


def test_conditional_remaining_and_total_adapter():
    model = SurvivalEstimator(
        [
            dict(output_tokens=n, workload_class=c, censored=False)
            for n, c in [(2, "a"), (6, "a"), (10, "b")]
        ]
    )
    assert model.remaining("unknown", 0) == pytest.approx(6)
    assert model.remaining("a", 0) == pytest.approx(4)
    assert model.remaining("a", 2) == 4
    assert model.remaining("a", 6) == 1
    assert model.predict_for_view(SimpleNamespace(workload_class="a", generated_tokens=3)) == 6
