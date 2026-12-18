from pathlib import Path
import polars as pl


def run_eda(
    numeric_path: str = "data/raw/train_numeric.csv",
    date_path: str = "data/raw/train_date.csv",
) -> None:
    num_file = Path(numeric_path)
    date_file = Path(date_path)

    if not num_file.exists():
        raise FileNotFoundError(f"Missing {num_file}. Put train_numeric.csv in data/raw/")

    num_lf = pl.scan_csv(num_file, infer_schema_length=None)
    num_cols = num_lf.collect_schema().names()

    summary_df = (
        num_lf.select(
            pl.len().alias("total_rows"),
            pl.col("Response").sum().alias("positives_1"),
            (pl.col("Response") == 0).sum().alias("negatives_0"),
            pl.col("Response").is_null().sum().alias("null_targets"),
        )
        .collect()
    )

    total_rows = summary_df["total_rows"][0]
    positives = summary_df["positives_1"][0]
    negatives = summary_df["negatives_0"][0]
    pos_rate = (positives / total_rows * 100) if total_rows else 0.0

    print("=== NUMERIC DATASET SUMMARY ===")
    print(f"Total columns (incl. Id & Response): {len(num_cols)}")
    print(f"Total rows: {total_rows:,}")
    print(f"Defects (Response=1): {positives:,} ({pos_rate:.4f}%)")
    print(f"Pass    (Response=0): {negatives:,}")
    print(f"Null targets:         {summary_df['null_targets'][0]:,}")

    sensor_cols = [c for c in num_cols if c not in ("Id", "Response")]
    if sensor_cols:
        cov_df = (
            num_lf.select(
                [pl.col(c).is_not_null().sum().alias(c) for c in sensor_cols]
            )
            .collect()
            .unpivot(variable_name="feature", value_name="non_null_count")
            .with_columns(
                (pl.col("non_null_count") / total_rows * 100).round(2).alias("non_null_pct")
            )
            .sort("non_null_count", descending=True)
        )
        print("\nTop 10 highest-coverage numeric features:")
        print(cov_df.head(10))
        print("\nBottom 5 lowest-coverage numeric features:")
        print(cov_df.tail(5))

    if date_file.exists():
        date_lf = pl.scan_csv(date_file, infer_schema_length=None)
        date_cols = date_lf.collect_schema().names()
        ts_cols = [c for c in date_cols if c != "Id"]

        date_summary = (
            date_lf.select(
                pl.len().alias("date_rows"),
                pl.min_horizontal(ts_cols).alias("min_timestamp") if ts_cols else pl.lit(None).alias("min_timestamp"),
                pl.max_horizontal(ts_cols).alias("max_timestamp") if ts_cols else pl.lit(None).alias("max_timestamp"),
            )
            .collect()
        )
        print("\n=== DATE DATASET SUMMARY ===")
        print(f"Total date columns (incl. Id): {len(date_cols)}")
        print(f"Total rows: {date_summary['date_rows'][0]:,}")
        print(f"Earliest timestamp: {date_summary['min_timestamp'][0]}")
        print(f"Latest timestamp:   {date_summary['max_timestamp'][0]}")
    else:
        print(f"\nNote: {date_file} not found yet; skipping date check.")


if __name__ == "__main__":
    run_eda()
