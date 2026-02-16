from __future__ import annotations

from typing import Generator, Hashable

import pandas as pd


def iter_chunks(
    df: pd.DataFrame,
    by: Hashable,
    size: int,
    *,
    check_sorted: bool = True,
) -> Generator[pd.DataFrame, None, None]:
    if size <= 0:
        raise ValueError("size must be > 0")

    n = len(df)
    if n == 0:
        return

    if by not in df.columns:
        raise KeyError(f"missing column: {by!r}")

    s = df[by]
    if check_sorted and not s.is_monotonic_increasing:
        raise ValueError(f"{by!r} must be sorted (monotonic non-decreasing)")

    if n <= size:
        yield df.iloc[:n]
        return

    cuts: list[int] = []
    start = 0

    prev = s.iloc[0]
    for i in range(1, n):
        cur = s.iloc[i]
        if cur != prev:
            if i - start >= size:
                cuts.append(i)
                start = i
            prev = cur

    if start < n:
        cuts.append(n)

    a = 0
    for b in cuts:
        yield df.iloc[a:b]
        a = b
