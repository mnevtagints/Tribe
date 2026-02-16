import pandas as pd
import pytest
from src.chunking import iter_chunks


def task_df():
    dfs = pd.date_range("2023-01-01 00:00:00", "2023-01-01 00:00:05", freq="s")
    return pd.DataFrame({"dt": dfs.repeat(3)})


def example_df():
    return pd.DataFrame(
        {
            "dt": pd.to_datetime(
                [
                    "2023-01-01 00:00:01",
                    "2023-01-01 00:00:01",
                    "2023-01-01 00:00:02",
                    "2023-01-01 00:00:02",
                    "2023-01-01 00:00:02",
                    "2023-01-01 00:00:03",
                ]
            )
        }
    )


def test_empty():
    df = pd.DataFrame({"dt": pd.to_datetime([])})
    assert list(iter_chunks(df, "dt", 3)) == []


def test_size_invalid():
    with pytest.raises(ValueError):
        list(iter_chunks(task_df(), "dt", 0))


def test_missing_column():
    with pytest.raises(KeyError):
        list(iter_chunks(pd.DataFrame({"x": [1]}), "dt", 1))


def test_requires_sorted():
    df = pd.DataFrame({"dt": pd.to_datetime(["2023-01-01 00:00:02", "2023-01-01 00:00:01"])})
    with pytest.raises(ValueError):
        list(iter_chunks(df, "dt", 2))


def test_covers_all_rows_in_order():
    df = task_df()
    chunks = list(iter_chunks(df, "dt", 4))
    rebuilt = pd.concat(chunks, ignore_index=True)
    pd.testing.assert_frame_equal(rebuilt, df.reset_index(drop=True))


def test_no_dt_overlap():
    df = task_df()
    chunks = list(iter_chunks(df, "dt", 4))
    seen = set()
    for ch in chunks:
        vals = set(ch["dt"].unique())
        assert seen.isdisjoint(vals)
        seen |= vals


def test_example_size_2():
    chunks = list(iter_chunks(example_df(), "dt", 2))
    assert [len(c) for c in chunks] == [2, 3, 1]
    for a, b in zip(chunks, chunks[1:]):
        assert a["dt"].iloc[-1] != b["dt"].iloc[0]


def test_example_size_3():
    chunks = list(iter_chunks(example_df(), "dt", 3))
    assert [len(c) for c in chunks] == [5, 1]


def test_example_size_6():
    chunks = list(iter_chunks(example_df(), "dt", 6))
    assert len(chunks) == 1
    assert len(chunks[0]) == 6
