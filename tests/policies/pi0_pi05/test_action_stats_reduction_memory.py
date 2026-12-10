"""Exact normalization must not retain every concatenated column simultaneously."""
import weakref

import numpy as np
import pytest

from lerobot.policies.pi05.transformed_action_stats import _reduce_action_values


@pytest.mark.parametrize("unequal_counts", [False, True])
def test_column_reduction_matches_previous_exact_statistics(unequal_counts, monkeypatch):
    rng = np.random.default_rng(812)
    source = rng.normal(size=(511, 13)).astype(np.float32)
    source[:, 3:5] = source[:, 3:5] > 0
    unchanged = source.copy()
    columns = [source[:511 - (index * 3 if unequal_counts else 0), index]
               for index in range(13)]
    parts = [[column[:73].copy(), column[73:301].copy(), column[301:].copy()]
             for column in columns]
    expected = {name: np.asarray([fn(column) for column in columns], dtype=np.float32)
                for name, fn in {
                    "min": np.min, "max": np.max,
                    "mean": lambda a: a.mean(dtype=np.float64),
                    "std": lambda a: a.std(dtype=np.float64),
                    **{name: lambda a, q=q: np.quantile(a, q) for name, q in
                       zip(("q01", "q10", "q50", "q90", "q99"), (.01, .1, .5, .9, .99))},
                }.items()}
    real_concatenate, real_quantile = np.concatenate, np.quantile
    previous = None
    reductions = 0

    def concatenate(blocks, *args, **kwargs):
        nonlocal previous
        if not any(blocks is column for column in parts):
            return real_concatenate(blocks, *args, **kwargs)
        if previous is not None:
            assert previous() is None, "previous concatenation must be released"
        value = real_concatenate(blocks, *args, **kwargs)
        previous = weakref.ref(value)
        return value

    def quantile(values, qs, *args, **kwargs):
        nonlocal reductions
        assert qs == (.01, .1, .5, .9, .99)[reductions % 5]
        assert kwargs["overwrite_input"] is True
        assert not parts[reductions // 5], "original column blocks must already be released"
        reductions += 1
        return real_quantile(values, qs, *args, **kwargs)

    monkeypatch.setattr(np, "concatenate", concatenate)
    monkeypatch.setattr(np, "quantile", quantile)
    actual = _reduce_action_values(parts, 511)
    assert reductions == 13 * 5
    assert all(not column for column in parts)
    assert previous() is None
    for name, values in expected.items():
        np.testing.assert_array_equal(actual[name], values)
    np.testing.assert_array_equal(actual["count"], np.asarray([511], dtype=np.int64))
    np.testing.assert_array_equal(source, unchanged)
