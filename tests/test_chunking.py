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


# Пустой DataFrame - чанков нет
def test_empty():
    df = pd.DataFrame({"dt": pd.to_datetime([])})
    assert list(iter_chunks(df, "dt", 3)) == []


# Размер чанка должен быть больше 0
def test_bad_size():
    with pytest.raises(ValueError):
        list(iter_chunks(task_df(), "dt", 0))


# Если нет нужной колонки - ошибка
def test_bad_col():
    with pytest.raises(KeyError):
        list(iter_chunks(pd.DataFrame({"x": [1]}), "dt", 1))


# Проверка, что данные отсортированы
def test_unsorted():
    df = pd.DataFrame({"dt": pd.to_datetime(["2023-01-01 00:00:02", "2023-01-01 00:00:01"])})
    with pytest.raises(ValueError):
        list(iter_chunks(df, "dt", 2))


# Проверяем, что строки не теряются и порядок сохраняется
def test_order():
    df = task_df()
    chunks = list(iter_chunks(df, "dt", 4))
    rebuilt = pd.concat(chunks, ignore_index=True)
    pd.testing.assert_frame_equal(rebuilt, df.reset_index(drop=True))


# Проверка, что даты не пересекаются между чанками
def test_no_overlap():
    df = task_df()
    chunks = list(iter_chunks(df, "dt", 4))
    seen = set()
    for ch in chunks:
        vals = set(ch["dt"].unique())
        assert seen.isdisjoint(vals)
        seen |= vals


# Проверка, что одинаковые даты не разрезаются на границе чанков
def test_boundary():
    df = task_df()
    chunks = list(iter_chunks(df, "dt", 4))
    for a, b in zip(chunks, chunks[1:]):
        assert a["dt"].iloc[-1] != b["dt"].iloc[0]


# Все чанки кроме последнего имеют размер >= size
def test_min_non_tail():
    df = example_df()
    size = 3
    chunks = list(iter_chunks(df, "dt", size))
    assert all(len(c) >= size for c in chunks[:-1])
    assert len(chunks[-1]) > 0


# Пример из задания: size=2 -> 3 чанка
def test_size2():
    chunks = list(iter_chunks(example_df(), "dt", 2))
    assert [len(c) for c in chunks] == [2, 3, 1]
    for a, b in zip(chunks, chunks[1:]):
        assert a["dt"].iloc[-1] != b["dt"].iloc[0]


# Пример из задания: size=3 -> 2 чанка
def test_size3():
    chunks = list(iter_chunks(example_df(), "dt", 3))
    assert [len(c) for c in chunks] == [5, 1]


# Пример из задания: size=6 -> один чанк
def test_size6():
    chunks = list(iter_chunks(example_df(), "dt", 6))
    assert len(chunks) == 1
    assert len(chunks[0]) == 6
