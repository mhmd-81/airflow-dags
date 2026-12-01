"""Starling training DAG.

Airflow orchestrates Starling training on the Ubuntu host through SSH.

check_env -> train -> summarize
"""

from datetime import timedelta

import pendulum

try:  # Airflow 3
    from airflow.providers.standard.operators.bash import BashOperator
    from airflow.sdk import DAG
except ImportError:  # Airflow 2
    from airflow import DAG
    from airflow.operators.bash import BashOperator


# Ubuntu host configuration
SSH_USER = "mhmd"
SSH_HOST = "172.18.0.1"
SSH_KEY = "/home/airflow/.ssh/id_ed25519"

PROJECT_DIR = "/home/mhmd/Desktop/Starling"
CONDA_INIT = "/home/mhmd/miniconda3/etc/profile.d/conda.sh"

SSH_OPTIONS = (
    f"-i {SSH_KEY} "
    "-o IdentitiesOnly=yes "
    "-o StrictHostKeyChecking=accept-new "
    "-o UserKnownHostsFile=/tmp/airflow_known_hosts "
    "-o ConnectTimeout=10"
)


def remote_command(script, argument_names=()):
    """Build a command that sends a script to the host through SSH."""

    if argument_names:
        local_args = " ".join(f'"${name}"' for name in argument_names)

        argument_setup = f"""
printf -v REMOTE_ARGS '%q ' {local_args}
"""
        remote_shell = f'"bash -s -- $REMOTE_ARGS"'
    else:
        argument_setup = ""
        remote_shell = '"bash -s"'

    return f"""
set -euo pipefail

{argument_setup}

ssh {SSH_OPTIONS} {SSH_USER}@{SSH_HOST} {remote_shell} <<'REMOTE_SCRIPT'
{script}
REMOTE_SCRIPT
"""


REMOTE_SETUP = f"""
set -eo pipefail

source {CONDA_INIT}
conda activate tf-gpu

export LD_LIBRARY_PATH="/usr/local/cuda-12.1/lib64:/usr/local/cuda/lib64:${{LD_LIBRARY_PATH:-}}"
export PYTHONPATH="{PROJECT_DIR}/src${{PYTHONPATH:+:$PYTHONPATH}}"

cd {PROJECT_DIR}
"""


CHECK_ENV = REMOTE_SETUP + """
echo "Checking Starling environment..."

test -f data/labeled_anomalies.csv
test -d data/train
test -d data/test

python -c "
import sys
import starling
import mlflow
import tensorflow as tf

print('Python:', sys.executable)
print('Starling:', starling.__file__)
print('MLflow:', mlflow.__version__)
print('TensorFlow:', tf.__version__)
print('GPUs:', tf.config.list_physical_devices('GPU'))

assert tf.config.list_physical_devices('GPU'), 'No GPU detected!'
"

echo "Environment check successful."
"""


TRAIN = REMOTE_SETUP + """
Q="$1"
WINDOW="$2"
LAG="$3"
FIT_FRAC="$4"
METHODS="$5"
CHANNELS="$6"
EXTRA_ARGS="$7"

read -r -a METHOD_ARGS <<< "$METHODS"
read -r -a CHANNEL_ARGS <<< "$CHANNELS"
read -r -a EXTRA_ARGS_ARRAY <<< "$EXTRA_ARGS"

echo "Starting Starling training..."
echo "GPU:"
nvidia-smi -L

ARGS=(
    --q "$Q"
    --window "$WINDOW"
    --lag "$LAG"
    --fit-frac "$FIT_FRAC"
    --methods "${METHOD_ARGS[@]}"
)

if [ -n "$CHANNELS" ]; then
    ARGS+=(--channels "${CHANNEL_ARGS[@]}")
fi

ARGS+=("${EXTRA_ARGS_ARRAY[@]}")

python -m starling.train "${ARGS[@]}"

echo "Training completed."
"""


SUMMARIZE = REMOTE_SETUP + """
python - <<'PYTHON_SCRIPT'
import mlflow

mlflow.set_tracking_uri("sqlite:///mlflow.db")

df = mlflow.search_runs(
    experiment_names=["starling-baselines"]
)

df = df[df["status"] == "FINISHED"]

if df.empty:
    print("No finished MLflow runs found.")
else:
    last = df["tags.batch_id"].dropna().max()

    if last is None:
        print("No batch_id found.")
    else:
        sel = df[df["tags.batch_id"] == last]

        print(
            "Latest batch:",
            last,
            "| Finished runs:",
            len(sel)
        )

        group_columns = [
            c for c in [
                "params.strategy",
                "params.method"
            ]
            if c in sel.columns
        ]

        metric_columns = [
            c for c in [
                "metrics.auc",
                "metrics.f1",
                "metrics.recall",
                "metrics.fpr"
            ]
            if c in sel.columns
        ]

        if group_columns and metric_columns:
            print(
                sel.groupby(group_columns)[metric_columns]
                .median()
                .round(3)
            )
        else:
            print("No matching metrics or grouping columns.")
PYTHON_SCRIPT
"""


with DAG(
    dag_id="starling_training",
    description="Train Starling baselines remotely using the host GPU",
    schedule=None,
    start_date=pendulum.datetime(2026, 1, 1, tz="UTC"),
    catchup=False,
    max_active_runs=1,
    dagrun_timeout=timedelta(hours=3),
    default_args={"retries": 0},
    params={
        "q": 0.99,
        "window": 101,
        "lag": 32,
        "fit_frac": 0.8,
        "methods": "rolling_median linear",
        "channels": "P-2 M-6",
        "extra_args": "",
    },
    tags=["starling", "mlops", "gpu"],
) as dag:

    check_env = BashOperator(
        task_id="check_env",
        bash_command=remote_command(CHECK_ENV),
        append_env=True,
    )

    train = BashOperator(
        task_id="train",
        bash_command=remote_command(
            TRAIN,
            argument_names=(
                "Q",
                "WINDOW",
                "LAG",
                "FIT_FRAC",
                "METHODS",
                "CHANNELS",
                "EXTRA_ARGS",
            ),
        ),
        env={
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
        bash_command=remote_command(SUMMARIZE),
        append_env=True,
    )

    check_env >> train >> summarize