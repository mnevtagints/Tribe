import argparse
import pandas as pd

from src.chunking import iter_chunks


def make_df() -> pd.DataFrame:
    dfs = pd.date_range("2023-01-01 00:00:00", "2023-01-01 00:00:05", freq="s")
    return pd.DataFrame({"dt": dfs.repeat(3)})


def format_dt_for_print(df: pd.DataFrame) -> pd.DataFrame:
    tmp = df.copy()
    tmp["dt"] = tmp["dt"].dt.strftime("%Y-%m-%d %H:%M:%S")
    return tmp


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--size", type=int, default=4)
    p.add_argument("--by", default="dt")
    args = p.parse_args()

    df = make_df()

    print("Original DataFrame:")
    print(format_dt_for_print(df).to_string(index=False))
    print()

    for i, ch in enumerate(iter_chunks(df, args.by, args.size), start=1):
        print(f"chunk {i} (Size={len(ch)})")
        print(format_dt_for_print(ch).to_string(index=False))
        print()


if __name__ == "__main__":
    main()