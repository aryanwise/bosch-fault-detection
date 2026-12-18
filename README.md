# Bosch fault detection

This project uses historical Bosch production-line measurements to rank manufactured parts for additional inspection. It compares logistic regression, LightGBM, and XGBoost on two feature sets, including production timing and station visits in the second run.

## Report and demo

- [Project report](report/bosch_fault_detection_report.pdf) covers data preparation, methods, results, and limitations.
- [Live inspection dashboard](https://aryanwise.github.io/bosch-fault-detection/) lets you move the inspection budget slider to compare Run 2 XGBoost against random inspection at the same budget. Its source is [docs/index.html](docs/index.html).
- [Run 2 metrics](outputs/metrics/evaluation_summary_2.json) and [precision–recall curves](outputs/figures/pr_curves_2.png) show the model comparisons.
- The [Run 1 notebook](notebooks/bosch_fault_detection_training.ipynb) records the original Colab training run. Use the commands below to rerun the updated pipeline locally.

## Results

The labeled dataset contains 1,183,747 parts and 6,879 recorded failures. Both runs use the same time-ordered split, with 946,997 parts for training and 236,750 parts for validation. The validation set has 964 recorded failures.

| Run 2 model | Average precision | Validation MCC |
|---|---:|---:|
| Logistic regression | 0.01691 | 0.09703 |
| LightGBM | 0.01963 | 0.09439 |
| XGBoost | 0.02053 | 0.09630 |

The validation defect rate gives a random-ranking average precision of 0.00407. The stored JSON uses the key `pr_auc` for average precision.

At the report's MCC-selected threshold of 0.70, XGBoost flagged 1,137 parts and found 105 failures. In the dashboard's fixed-budget example, inspecting the highest-ranked 1% takes 2,367 inspections and finds 115 failures. Random inspection at that budget would find 9.6 failures on average, calculated as 2,367 × 964 / 236,750.

These are retrospective validation results. The validation data guided early stopping and threshold selection. Some features describe the full production path and may become available only late in production. The results support an inspection-prioritization prototype. An independent test period and a defined prediction point are future work.

## Rerun the updated pipeline

Use Python 3.12 or later and `uv`. Download `train_numeric.csv` and `train_date.csv` and place them in `data/raw/`. [Bosch Production Line Performance dataset](https://www.kaggle.com/competitions/bosch-production-line-performance/data)

From the project directory, run:

```bash
uv sync --locked
uv run python -m src.prepare_data
uv run python -m src.train_2
uv run python -c "from src.evaluate import evaluate_predictions; evaluate_predictions('outputs/v2/predictions/val_predictions.parquet', 'outputs/v2')"
```

The preparation step writes feature tables to `data/processed/`. Training and evaluation write results to `outputs/v2/`. The report, dashboard, and saved results linked above describe the original validation runs. The dashboard includes aggregate counts and runs independently of the training environment.
