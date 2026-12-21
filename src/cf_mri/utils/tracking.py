import os
import subprocess
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import matplotlib.pyplot as plt
import mlflow
import numpy as np
from lightning.pytorch.loggers import MLFlowLogger
from mlflow.tracking import MlflowClient
from sklearn.metrics import ConfusionMatrixDisplay

from cf_mri.utils.env import REPO_ROOT, load_dotenv


def configure_tracking() -> str:
    load_dotenv()
    uri = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{REPO_ROOT / 'mlflow.db'}")
    if uri.startswith("sqlite:///") and not uri.startswith("sqlite:////"):
        uri = f"sqlite:///{REPO_ROOT / uri.removeprefix('sqlite:///')}"
    mlflow.set_tracking_uri(uri)
    artifact_root = os.environ.get("MLFLOW_ARTIFACT_ROOT")
    if artifact_root:
        os.environ.setdefault("MLFLOW_ARTIFACT_ROOT", artifact_root)
    return uri


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            text=True,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def sanitize_param_name(name: str) -> str:
    cleaned = []
    for char in str(name):
        cleaned.append(char if char.isalnum() or char in "._- /:" else "_")
    return "".join(cleaned)


def slug(text: str) -> str:
    cleaned = []
    for char in str(text).lower():
        cleaned.append(char if char.isalnum() else "_")
    name = "".join(cleaned)
    while "__" in name:
        name = name.replace("__", "_")
    return name.strip("_")


def metric_key(split: str, metric: str, name: str | None = None) -> str:
    key = f"{split}/{metric}"
    if name:
        key = f"{key}_{slug(name)}"
    return key


def sanitize_metric_name(name: str) -> str:
    if "/" in str(name):
        split, rest = str(name).split("/", 1)
        return f"{slug(split)}/{slug(rest)}"
    return slug(name)


class SafeMLFlowLogger(MLFlowLogger):
    def log_hyperparams(self, params, *args, **kwargs):
        if hasattr(params, "items") or hasattr(params, "__dict__"):
            flat = flatten("", dict(params) if hasattr(params, "items") else vars(params))
            params = {sanitize_param_name(key): value for key, value in flat.items()}
        return super().log_hyperparams(params, *args, **kwargs)

    def log_metrics(self, metrics, step=None):
        metrics = {sanitize_metric_name(key): value for key, value in metrics.items()}
        return super().log_metrics(metrics, step=step)


def flatten(prefix: str, value, out: dict | None = None) -> dict:
    out = {} if out is None else out
    if isinstance(value, dict):
        for key, child in value.items():
            if str(key).startswith("_"):
                continue
            flatten(f"{prefix}.{key}" if prefix else str(key), child, out)
    elif isinstance(value, (list, tuple)):
        out[prefix] = ",".join(str(item) for item in value)
    else:
        out[prefix] = value
    return out


def make_logger(experiment: str, run_name: str | None = None, run_id: str | None = None) -> SafeMLFlowLogger:
    # Close the previous run against its own store before switching URIs.
    if mlflow.active_run() is not None:
        mlflow.end_run()
    uri = configure_tracking()
    artifact_root = os.environ.get("MLFLOW_ARTIFACT_ROOT")
    logger = SafeMLFlowLogger(
        experiment_name=experiment,
        run_name=run_name,
        tracking_uri=uri,
        artifact_location=str((REPO_ROOT / artifact_root).resolve()) if artifact_root else None,
        log_model=False,
        run_id=run_id,
    )
    _ = logger.experiment
    # Point mlflow.log_* calls at the Lightning run instead of a separate one.
    mlflow.start_run(run_id=logger.run_id)
    return logger


STAGE_SECTIONS = {
    "predictor": ("feature_pred",),
    "diffusion": ("feature_mod", "augmentation"),
    "diffusion-eval": ("feature_mod", "augmentation"),
    "segmentation": ("segmentation", "augmentation"),
    "segmentation-eval": ("segmentation",),
}


def stage_params(config: dict, stage: str) -> dict:
    skip = {"feature_pred", "feature_mod", "segmentation", "augmentation"}
    shared = {
        key: value
        for key, value in config.items()
        if key not in skip and not str(key).startswith("_")
    }
    params = flatten("", shared)
    for section in STAGE_SECTIONS[stage]:
        params.update(flatten("", config.get(section, {})))
    return params


def log_run_metadata(logger: SafeMLFlowLogger, config: dict, stage: str) -> None:
    logger.log_hyperparams({sanitize_param_name(key): value for key, value in stage_params(config, stage).items()})
    mlflow.set_tags(
        {
            "stage": stage,
            "git_commit": git_commit(),
            "patient_subset": config.get("patient_subset", "unsegmented"),
            "config_path": config.get("_config_path", ""),
            "smoke": "true" if config.get("_smoke") else "false",
        }
    )
    public = {key: value for key, value in config.items() if not str(key).startswith("_")}
    mlflow.log_dict(public, "config.yaml")


def log_image(key: str, image, step: int | None = None) -> None:
    if mlflow.active_run() is None:
        return
    array = image.detach().cpu().numpy() if hasattr(image, "detach") else np.asarray(image)
    array = np.clip(array, 0, 1)
    if array.ndim == 3 and array.shape[0] in (1, 3):
        array = np.transpose(array, (1, 2, 0))
    mlflow.log_image(array, key=key, step=step)


def log_confusion_matrix(key: str, preds, y_true, class_names) -> None:
    if mlflow.active_run() is None:
        return
    if isinstance(class_names, dict):
        class_names = [class_names[index] for index in range(len(class_names))]
    labels = list(range(len(class_names)))
    fig, axis = plt.subplots(figsize=(8, 8))
    counts = np.asarray(preds)
    if y_true is None and counts.ndim == 2:
        ConfusionMatrixDisplay(
            confusion_matrix=counts,
            display_labels=list(class_names),
        ).plot(ax=axis, colorbar=False, xticks_rotation=45)
    else:
        ConfusionMatrixDisplay.from_predictions(
            y_true,
            preds,
            labels=labels,
            display_labels=list(class_names),
            ax=axis,
            colorbar=False,
            xticks_rotation=45,
        )
    plt.setp(axis.get_xticklabels(), ha="right", rotation_mode="anchor")
    fig.tight_layout()
    artifact = sanitize_metric_name(key).replace("/", "_") + ".png"
    mlflow.log_figure(fig, artifact)
    plt.close(fig)


def resolve_checkpoint(spec: str) -> str:
    """Return a local checkpoint path from a file, MLflow URI, or run id."""
    path = Path(spec)
    if path.is_file():
        return str(path.resolve())
    configure_tracking()
    client = MlflowClient()
    run_id, artifact_path = _checkpoint_artifact(client, spec)
    downloaded = Path(mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path=artifact_path))
    if downloaded.is_file():
        return str(downloaded)
    matches = sorted(downloaded.rglob("*.ckpt"))
    if not matches:
        raise FileNotFoundError(f"No checkpoint found for {spec}")
    return str(matches[-1])


def _checkpoint_artifact(client: MlflowClient, spec: str) -> tuple[str, str]:
    if spec.startswith("models:/"):
        rest = spec[len("models:/") :]
        if "@" in rest:
            name, alias = rest.split("@", 1)
        elif "/" in rest:
            name, alias = rest.split("/", 1)
        else:
            raise FileNotFoundError(f"Model URI needs an alias: {spec}")
        source = client.get_model_version_by_alias(name, alias).source
        if not source.startswith("runs:/"):
            raise FileNotFoundError(f"Unsupported model source: {source}")
        spec = source
    if spec.startswith("runs:/"):
        run_id, _, artifact_path = spec[len("runs:/") :].partition("/")
        return run_id, artifact_path or "checkpoints"
    artifacts = client.list_artifacts(spec, "checkpoints")
    checkpoints = [item.path for item in artifacts if item.path.endswith(".ckpt")]
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoint found for {spec}")
    preferred = next((item for item in checkpoints if item.endswith("last.ckpt")), checkpoints[0])
    return spec, preferred


def lightning_last_checkpoint(experiment_id: str, run_id: str) -> Path:
    return REPO_ROOT / str(experiment_id) / run_id / "checkpoints" / "last.ckpt"


def resolve_continue(experiment: str) -> dict:
    """Continue the newest last.ckpt for this stage."""
    configure_tracking()
    client = MlflowClient()
    experiment_info = client.get_experiment_by_name(experiment)
    if experiment_info is None:
        raise FileNotFoundError(f"No MLflow experiment named {experiment}")
    checkpoints = sorted(
        (REPO_ROOT / str(experiment_info.experiment_id)).glob("*/checkpoints/last.ckpt"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not checkpoints:
        raise FileNotFoundError(f"No last.ckpt found for experiment {experiment}")
    checkpoint = checkpoints[0]
    run_id = checkpoint.parent.parent.name
    run = client.get_run(run_id)
    return {
        "run_id": run_id,
        "experiment_id": experiment_info.experiment_id,
        "checkpoint": str(checkpoint.resolve()),
        "run_name": run.info.run_name or "",
    }


def fit_with_checkpoint(
    trainer,
    model,
    datamodule,
    logger,
    checkpoint_callback,
    model_name: str,
    register: bool = True,
    ckpt_path: str | None = None,
) -> None:
    try:
        trainer.fit(model=model, datamodule=datamodule, ckpt_path=ckpt_path)
    except BaseException:
        path = checkpoint_callback.last_model_path or checkpoint_callback.best_model_path
        if not path:
            fallback = lightning_last_checkpoint(str(logger.experiment_id), logger.run_id)
            path = str(fallback) if fallback.is_file() else ""
        if path:
            log_checkpoint(logger, path, model_name, register=False)
        raise
    log_checkpoint(
        logger,
        checkpoint_callback.last_model_path or checkpoint_callback.best_model_path,
        model_name,
        register=register,
    )


def log_checkpoint(logger: SafeMLFlowLogger, checkpoint_path: str | Path, model_name: str, register: bool = True) -> None:
    path = Path(checkpoint_path)
    if not path.is_file():
        return
    logger.experiment.log_artifact(logger.run_id, str(path), artifact_path="checkpoints")
    if not register:
        return
    source = f"runs:/{logger.run_id}/checkpoints/{path.name}"
    client = MlflowClient()
    try:
        client.create_registered_model(model_name)
    except Exception:
        pass
    version = client.create_model_version(name=model_name, source=source, run_id=logger.run_id)
    client.set_registered_model_alias(model_name, "current", version.version)
