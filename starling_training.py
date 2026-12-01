"""Starling training DAG.

check_env -> train -> summarize

`train` runs the same entry point you run by hand: `python -m starling.train`.
It runs with the project's own Python (the tf-gpu conda env), inside the project
folder, so relative paths (data/, mlflow.db) behave exactly as they do in your terminal.
This file imports nothing from starling, so Airflow's own environment does not need it.
"""
import os
from datetime import timedelta

import pendulum

try:  # Airflow 3
    from airflow.providers.standard.operators.bash import BashOperator
    from airflow.sdk import DAG
except ImportError:  # Airflow 2
    from airflow import DAG
    from airflow.operators.bash import BashOperator

PROJECT_DIR = os.environ.get("STARLING_HOME", "/home/mhmd/Desktop/Starling")
PYTHON = os.environ.get("STARLING_PYTHON", "/home/mhmd/miniconda3/envs/tf-gpu/bin/python")

# Parameters travel to the shell as environment variables, never pasted into the command text,
# so a value typed in the "Trigger" form cannot be run as a command.
BASE_ENV = {"PROJECT_DIR": PROJECT_DIR, "PY": PYTHON}

CHECK_ENV = """
set -euo pipefail
cd "$PROJECT_DIR"
test -f data/labeled_anomalies.csv && test -d data/train && test -d data/test
"$PY" -c "import starling, mlflow; print('starling from', starling.__file__)"
"""

TRAIN = """
set -euo pipefail
cd "$PROJECT_DIR"
ARGS="--q $Q --window $WINDOW --lag $LAG --fit-frac $FIT_FRAC --methods $METHODS"
if [ -n "$CHANNELS" ]; then ARGS="$ARGS --channels $CHANNELS"; fi
echo "running: python -m starling.train $ARGS $EXTRA_ARGS"
"$PY" -m starling.train $ARGS $EXTRA_ARGS
"""

SUMMARIZE = """
set -euo pipefail
cd "$PROJECT_DIR"
"$PY" - <<'EOF'
import mlflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")
df = mlflow.search_runs(experiment_names=["starling-baselines"])
df = df[df["status"] == "FINISHED"]
last = df["tags.batch_id"].dropna().max()
sel = df[df["tags.batch_id"] == last]
print("latest batch:", last, "| finished runs:", len(sel))
by = [c for c in ["params.strategy", "params.method"] if c in sel.columns]
cols = ["metrics.auc", "metrics.f1", "metrics.recall", "metrics.fpr"]
print(sel.groupby(by)[cols].median().round(3))
EOF
"""

with DAG(
    dag_id="starling_training",
    description="Train and log the Starling anomaly-detection baselines to MLflow",
    schedule=None,  # manual trigger: the dataset is static, so a schedule would only repeat identical runs
    start_date=pendulum.datetime(2026, 1, 1, tz="UTC"),
    catchup=False,
    max_active_runs=1,
    dagrun_timeout=timedelta(hours=3),
    default_args={"retries": 0},  # a retry would re-log the whole batch and duplicate runs in MLflow
    params={
        "q": 0.99,
        "window": 101,
        "lag": 32,
        "fit_frac": 0.8,
        "methods": "rolling_median linear",
        "channels": "P-2 M-6",  # quick smoke run; set to an empty string for all 81 channels
        "extra_args": "",       # e.g. "--strategies static periodic drift" once train.py supports it
    },
    tags=["starling", "mlops"],
) as dag:
    check_env = BashOperator(
        task_id="check_env",
        bash_command=CHECK_ENV,
        env=BASE_ENV,
        append_env=True,
    )

    train = BashOperator(
        task_id="train",
        bash_command=TRAIN,
        env={
            **BASE_ENV,
            "Q": "{{ params.q }}",
            "WINDOW": "{{ params.window }}",
            "LAG": "{{ params.lag }}",
            "FIT_FRAC": "{{ params.fit_frac }}",
            "METHODS": "{{ params.methods }}",
            "CHANNELS": "{{ params.channels }}",
            "EXTRA_ARGS": "{{ params.extra_args }}",
        },
        append_env=True,
    )

    summarize = BashOperator(
        task_id="summarize",
        bash_command=SUMMARIZE,
        env=BASE_ENV,
        append_env=True,
    )

    check_env >> train >> summarize