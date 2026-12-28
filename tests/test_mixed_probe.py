from benchmarks.mixed_probe import matrix, measure


def test_shape_and_mismatch_accounting():
    assert len(matrix(2)) == 2 * len(matrix(1))
    cases = [(1, 128, 128)] * 3

    def event(i, grants):
        return dict(
            event="step",
            step=i,
            monotonic_s=i * 0.05,
            kv_before=0.3,
            ready_decodes=["stream-0-0"],
            allocations=grants,
        )

    events = [
        event(1, {"stream-0-0": 1, "probe-0": 128}),
        event(2, {"stream-0-0": 1}),
        event(3, {"probe-1": 64}),
        event(4, {}),
    ]
    matched, wrong, missing = measure(events, cases)
    assert matched["matched"] and matched["gap_ms"] == 50
    assert not wrong["matched"] and wrong["prompt"] == 64
    assert not missing["matched"] and missing["gap_ms"] is None
