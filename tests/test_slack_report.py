from itertools import product

import numpy as np
import pytest

from benchmarks.slack_report import paired


def test_exact_pairs():
    values = [-3, 1, 5, 7]
    expected = [np.mean(x) for x in product(values, repeat=4)]
    assert paired(values)["ci95"] == pytest.approx(
        np.quantile(expected, [0.025, 0.975], method="inverted_cdf")
    )
    assert paired([1] * 8)["sign_flip_p"] == 2 / 256
    assert paired([0] * 8)["sign_flip_p"] == 1
    with pytest.raises(ValueError):
        paired([1, float("nan")])
