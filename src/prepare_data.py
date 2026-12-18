from pathlib import Path
import polars as pl

# from features import build_feature_expressions, select_high_coverage_sensors
from src.features_2 import build_feature_expressions, select_high_coverage_sensors


def prepare_datasets(
    numeric_path: str = "data/raw/train_numeric.csv",
    date_path: str = "data/raw/train_date.csv",
    out_dir: str = "data/processed",
    val_fraction: float = 0.20,
    min_coverage_pct: float = 50.0,
    max_sensor_cols: int = 40,
) -> tuple[Path, Path]:
    num_file = Path(numeric_path)
    date_file = Path(date_path)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if not num_file.exists() or not date_file.exists():
        raise FileNotFoundError("Ensure both train_numeric.csv and train_date.csv exist in data/raw/")

    num_lf = pl.scan_csv(num_file, infer_schema_length=None)
    date_lf = pl.scan_csv(date_file, infer_schema_length=None)

    num_cols = num_lf.collect_schema().names()
    date_cols = date_lf.collect_schema().names()
    total_rows = num_lf.select(pl.len()).collect().item()
    sensor_cols = [c for c in num_cols if c not in ("Id", "Response")]

    high_cov_sensors = select_high_coverage_sensors(
        num_lf=num_lf,
        sensor_cols=sensor_cols,
        total_rows=total_rows,
        min_coverage_pct=min_coverage_pct,
        max_cols=max_sensor_cols,
    )
    exprs, feature_names = build_feature_expressions(
        numeric_cols=num_cols,
        date_cols=date_cols,
        selected_sensors=high_cov_sensors,
    )

    """ join numeric and date streams on Id before computing row-level features"""
    joined_lf = num_lf.join(date_lf, on="Id", how="left")
    feat_df = joined_lf.select(exprs).collect()

    """ time-ordered split: sort by first_ts (nulls last) so later runs form validation"""
    feat_df = feat_df.with_columns(
        pl.col("first_ts").fill_null(float("inf")).alias("_sort_ts")
    ).sort(["_sort_ts", "Id"]).drop("_sort_ts")

    split_idx = int(len(feat_df) * (1.0 - val_fraction))
    train_df = feat_df.slice(0, split_idx)
    val_df = feat_df.slice(split_idx, len(feat_df) - split_idx)

    # train_path = out_path / "train_features.parquet"
    # val_path = out_path / "val_features.parquet"
    train_path = out_path / "train_features_v2.parquet"
    val_path = out_path / "val_features_v2.parquet"

    train_df.write_parquet(train_path, compression="zstd")
    val_df.write_parquet(val_path, compression="zstd")

    train_pos = train_df["Response"].sum()
    val_pos = val_df["Response"].sum()
    print("=== DATASET PREPARATION COMPLETE ===")
    print(f"Features count: {len(feature_names)}")
    print(f"Train rows: {len(train_df):,} | Defects: {train_pos:,} ({train_pos / len(train_df) * 100:.4f}%)")
    print(f"Val rows:   {len(val_df):,} | Defects: {val_pos:,} ({val_pos / len(val_df) * 100:.4f}%)")
    print(f"Saved: {train_path}")
    print(f"Saved: {val_path}")

    return train_path, val_path


if __name__ == "__main__":
    prepare_datasets()
