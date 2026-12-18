import re
import polars as pl


def extract_line_id(col_name: str) -> str | None:
    match = re.match(r"^(L\d+)_", col_name)
    return match.group(1) if match else None


def extract_station_id(col_name: str) -> str | None:
    match = re.match(r"^(L\d+_S\d+)_", col_name)
    return match.group(1) if match else None


def select_high_coverage_sensors(
    num_lf: pl.LazyFrame,
    sensor_cols: list[str],
    total_rows: int,
    min_coverage_pct: float = 50.0,
    max_cols: int = 50,
) -> list[str]:
    """Return top sensor column names meeting minimum non-null percentage."""
    if not sensor_cols or total_rows <= 0:
        return []

    cov_df = num_lf.select(
        [pl.col(c).is_not_null().sum().alias(c) for c in sensor_cols]
    ).collect()

    ranked: list[tuple[str, float]] = []
    for col in sensor_cols:
        pct = (cov_df[col][0] / total_rows) * 100.0
        if pct >= min_coverage_pct:
            ranked.append((col, pct))

    ranked.sort(key=lambda item: item[1], reverse=True)
    return [col for col, _ in ranked[:max_cols]]


def build_feature_expressions(
    numeric_cols: list[str],
    date_cols: list[str],
    selected_sensors: list[str] | None = None,
    top_n_fallback: int = 40,
) -> tuple[list[pl.Expr], list[str]]:
    """Build deterministic, per-part feature expressions without cross-row leakage."""
    sensor_cols = [c for c in numeric_cols if c not in ("Id", "Response")]
    ts_cols = [c for c in date_cols if c != "Id"]

    exprs: list[pl.Expr] = [
        pl.col("Id"),
        pl.col("Response").cast(pl.Int8),
    ]

    """Overall & production-line non-null sensor counts"""
    if sensor_cols:
        exprs.append(
            pl.sum_horizontal([pl.col(c).is_not_null().cast(pl.Int16) for c in sensor_cols])
            .alias("num_sensor_non_null_count")
        )

        lines = sorted({line for c in sensor_cols if (line := extract_line_id(c)) is not None})
        for line in lines:
            line_cols = [c for c in sensor_cols if c.startswith(f"{line}_")]
            if line_cols:
                exprs.append(
                    pl.sum_horizontal([pl.col(c).is_not_null().cast(pl.Int16) for c in line_cols])
                    .alias(f"sensors_{line.lower()}_count")
                )

        """Station-visit binary flags (captures exact routing through stations)"""
        stations = sorted({st for c in sensor_cols if (st := extract_station_id(c)) is not None})
        station_flag_exprs: list[pl.Expr] = []
        for st in stations:
            st_cols = [c for c in sensor_cols if c.startswith(f"{st}_")]
            if st_cols:
                flag = pl.any_horizontal([pl.col(c).is_not_null() for c in st_cols]).cast(pl.Int8)
                station_flag_exprs.append(flag)
                exprs.append(flag.alias(f"visited_{st.lower()}"))

        if station_flag_exprs:
            exprs.append(
                pl.sum_horizontal(station_flag_exprs).cast(pl.Int16).alias("total_stations_visited")
            )

    """Global & per-line cycle timing from train_date.csv"""
    if ts_cols:
        min_ts = pl.min_horizontal(ts_cols)
        max_ts = pl.max_horizontal(ts_cols)
        total_cycle = max_ts - min_ts
        date_count = pl.sum_horizontal([pl.col(c).is_not_null().cast(pl.Int16) for c in ts_cols])

        exprs.extend([
            min_ts.alias("first_ts"),
            max_ts.alias("last_ts"),
            total_cycle.alias("total_cycle_time"),
            date_count.alias("date_non_null_count"),
            (total_cycle / pl.when(date_count > 0).then(date_count).otherwise(None))
            .cast(pl.Float32)
            .alias("avg_time_per_station_ts"),
        ])

        date_lines = sorted({line for c in ts_cols if (line := extract_line_id(c)) is not None})
        for line in date_lines:
            line_ts_cols = [c for c in ts_cols if c.startswith(f"{line}_")]
            if line_ts_cols:
                l_min = pl.min_horizontal(line_ts_cols)
                l_max = pl.max_horizontal(line_ts_cols)
                exprs.append((l_max - l_min).cast(pl.Float32).alias(f"dwell_{line.lower()}"))

    """Selected high-coverage sensor values"""
    chosen_sensors = (
        selected_sensors if selected_sensors is not None else sensor_cols[:top_n_fallback]
    )
    for col in chosen_sensors:
        if col in sensor_cols:
            exprs.append(pl.col(col).cast(pl.Float32).alias(col))

    """Deduplicate by output name while preserving order"""
    seen: set[str] = set()
    unique_exprs: list[pl.Expr] = []
    feature_names: list[str] = []

    for expr in exprs:
        out_name = expr.meta.output_name()
        if out_name not in seen:
            seen.add(out_name)
            unique_exprs.append(expr)
            if out_name not in ("Id", "Response"):
                feature_names.append(out_name)

    return unique_exprs, feature_names


if __name__ == "__main__":
    num_lf = pl.scan_csv("data/raw/train_numeric.csv", infer_schema_length=None)
    date_lf = pl.scan_csv("data/raw/train_date.csv", infer_schema_length=None)

    num_cols = num_lf.collect_schema().names()
    date_cols = date_lf.collect_schema().names()
    total_rows = num_lf.select(pl.len()).collect().item()
    sensor_cols = [c for c in num_cols if c not in ("Id", "Response")]

    high_cov_sensors = select_high_coverage_sensors(
        num_lf=num_lf,
        sensor_cols=sensor_cols,
        total_rows=total_rows,
        min_coverage_pct=50.0,
        max_cols=40,
    )
    exprs, feat_names = build_feature_expressions(
        numeric_cols=num_cols,
        date_cols=date_cols,
        selected_sensors=high_cov_sensors,
    )

    print(f"High-coverage sensors selected (>=50%): {len(high_cov_sensors)}")
    print(f"Total engineered features: {len(feat_names)}")
    print("Sample new features:", [f for f in feat_names if f.startswith(("visited_", "dwell_", "avg_", "total_stations"))][:10])
