from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
from lightning.pytorch import Trainer
from torch.utils.data import DataLoader, TensorDataset
import lightning as L

from cf_mri.pl_models.UNet_Segmentation import UNet_Segmentation
from cf_mri.utils.profile import config_from_args, load_config, run_name_for
from monai.networks.layers.factories import Norm
from cf_mri.utils.env import REPO_ROOT
from cf_mri.utils.tracking import (
    fit_with_checkpoint,
    lightning_last_checkpoint,
    log_confusion_matrix,
    log_image,
    log_run_metadata,
    make_logger,
    metric_key,
    resolve_checkpoint,
    resolve_continue,
)


def test_named_profiles_load():
    for name in ("default", "8gb"):
        config = load_config(profile=name)
        assert config["profile"] == name
        assert "feature_pred" in config
        assert Path(config["_config_path"]).name == f"{name}.yaml"


def test_metric_key_is_lowercase_snake_case():
    assert metric_key("val", "acc", "Field Strength (Tesla)") == "val/acc_field_strength_tesla"
    assert metric_key("test", "mse", "TE (Echo Time)") == "test/mse_te_echo_time"
    assert metric_key("test", "fid") == "test/fid"


def test_smoke_flags_prefix_the_run_name():
    full = config_from_args(Namespace(profile="8gb", config=None, max_epochs=None, subset=1.0))
    smoke = config_from_args(Namespace(profile="8gb", config=None, max_epochs=1, subset=0.02))
    full_name = run_name_for(full, "predictor")
    smoke_name = run_name_for(smoke, "predictor")
    assert full_name.startswith("predictor-")
    assert smoke_name.startswith("smoke-predictor-")
    assert full_name != run_name_for(full, "predictor")


def test_custom_config_file(tmp_path: Path):
    source = Path("configs/8gb.yaml").read_text()
    path = tmp_path / "experiment.yaml"
    path.write_text(source.replace("profile: 8gb", "profile: experiment"))
    config = load_config(config=str(path))
    assert config["profile"] == "experiment"
    assert config["patient_subset"] == "segmented"


def test_mlflow_logs_config_image_and_matrix(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.setenv("MLFLOW_ARTIFACT_ROOT", str(tmp_path / "mlartifacts"))
    logger = make_logger("test-experiment", run_name="smoke")
    log_run_metadata(logger, load_config(profile="8gb"), "predictor")
    log_image("examples", torch.zeros(8, 8))
    log_confusion_matrix("test/cm", np.array([0, 1, 1]), np.array([0, 1, 0]), ["a", "b"])
    logger.log_metrics({"val/acc_Field Strength (Tesla)": 0.5}, step=1)

    run = logger.experiment.get_run(logger.run_id)
    artifacts = {item.path for item in logger.experiment.list_artifacts(logger.run_id)}
    assert {"config.yaml", "test_cm.png", "images"} <= artifacts
    assert run.data.tags["stage"] == "predictor"
    assert run.data.metrics["val/acc_field_strength_tesla"] == 0.5
    assert run.data.params["batch_size"] == "256"
    assert "feature_pred.batch_size" not in run.data.params
    assert "feature_mod.batch_size" not in run.data.params
    assert run.info.artifact_uri.startswith(str(tmp_path / "mlartifacts"))
    assert len(logger.experiment.search_runs([logger.experiment_id])) == 1

    class Tiny(L.LightningModule):
        def training_step(self, batch, batch_idx):
            loss = (batch[0] * self.weight).mean()
            self.log("train/loss", loss)
            return loss

        def configure_optimizers(self):
            return torch.optim.SGD(self.parameters(), lr=0.1)

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))

    loader = DataLoader(TensorDataset(torch.ones(4, 1)), batch_size=2)
    trainer = Trainer(max_epochs=1, logger=logger, enable_checkpointing=False, accelerator="cpu")
    trainer.fit(Tiny(), loader)
    logger.experiment.set_terminated(logger.run_id)


def test_interrupted_fit_still_logs_checkpoint(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.setenv("MLFLOW_ARTIFACT_ROOT", str(tmp_path / "mlartifacts"))
    logger = make_logger("interrupt-test")
    checkpoint = tmp_path / "last.ckpt"
    checkpoint.write_bytes(b"partial")

    class Boom:
        last_model_path = str(checkpoint)
        best_model_path = ""

    class Trainer:
        def fit(self, model, datamodule, ckpt_path=None):
            raise KeyboardInterrupt

    try:
        fit_with_checkpoint(Trainer(), None, None, logger, Boom(), "predictor", register=True)
    except KeyboardInterrupt:
        pass
    artifacts = {item.path for item in logger.experiment.list_artifacts(logger.run_id, "checkpoints")}
    assert "checkpoints/last.ckpt" in artifacts
    logger.experiment.set_terminated(logger.run_id)


def test_resolve_checkpoint_accepts_a_file(tmp_path: Path):
    checkpoint = tmp_path / "last.ckpt"
    checkpoint.write_bytes(b"ckpt")
    assert resolve_checkpoint(str(checkpoint)) == str(checkpoint.resolve())


def test_resolve_checkpoint_reads_registry_alias(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.setenv("MLFLOW_ARTIFACT_ROOT", str(tmp_path / "mlartifacts"))
    logger = make_logger("registry-test")
    checkpoint = tmp_path / "last.ckpt"
    checkpoint.write_bytes(b"ckpt")
    from cf_mri.utils.tracking import log_checkpoint

    log_checkpoint(logger, checkpoint, "predictor")
    resolved = Path(resolve_checkpoint("models:/predictor@current"))
    assert resolved.is_file()
    assert resolved.read_bytes() == b"ckpt"
    logger.experiment.set_terminated(logger.run_id)


def test_make_logger_can_reopen_a_run(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.setenv("MLFLOW_ARTIFACT_ROOT", str(tmp_path / "mlartifacts"))
    logger = make_logger("reopen-test", run_name="first")
    run_id = logger.run_id
    logger.experiment.set_terminated(run_id, status="FAILED")

    reopened = make_logger("reopen-test", run_id=run_id)
    assert reopened.run_id == run_id
    assert len(reopened.experiment.search_runs([reopened.experiment_id])) == 1
    reopened.experiment.set_terminated(run_id)


def test_resolve_continue_uses_the_newest_last_checkpoint(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.setenv("MLFLOW_ARTIFACT_ROOT", str(tmp_path / "mlartifacts"))
    older = make_logger("continue-test", run_name="older")
    older_ckpt = lightning_last_checkpoint(str(older.experiment_id), older.run_id)
    older_ckpt.parent.mkdir(parents=True, exist_ok=True)
    older_ckpt.write_bytes(b"older")
    older.experiment.set_terminated(older.run_id)

    newer = make_logger("continue-test", run_name="newer")
    newer_ckpt = lightning_last_checkpoint(str(newer.experiment_id), newer.run_id)
    newer_ckpt.parent.mkdir(parents=True, exist_ok=True)
    newer_ckpt.write_bytes(b"newer")
    newer.experiment.set_terminated(newer.run_id, status="FAILED")

    found = resolve_continue("continue-test")
    assert found["run_id"] == newer.run_id
    assert Path(found["checkpoint"]) == newer_ckpt.resolve()
    assert found["checkpoint"].startswith(str(REPO_ROOT))

    for checkpoint in (older_ckpt, newer_ckpt):
        checkpoint.unlink()
        checkpoint.parent.rmdir()
        checkpoint.parent.parent.rmdir()


def test_segmentation_confusion_counts_true_class_by_prediction():
    model = UNet_Segmentation(
        model_hparams={
            "batch_size": 1,
            "spatial_size": (1, 3),
            "loss": "dice",
            "include_background": True,
            "weights": None,
            "aug_ratio": None,
        },
        unet_hprams={
            "spatial_dims": 2,
            "in_channels": 1,
            "out_channels": 3,
            "channels": (2, 2),
            "strides": (2,),
            "num_res_units": 0,
            "dropout": 0,
            "norm": Norm.BATCH,
        },
        optimizer_name="Adam",
        optimizer_hparams={"lr": 1e-3, "weight_decay": 0},
    )
    model.dice_metric = lambda y_pred, y: None
    model.mean_dice_metric = lambda y_pred, y: None
    # One pixel of each true class. The middle pixel is predicted as class 2.
    model.pred = lambda imgs: torch.tensor([[[[0, 2, 2]]]])
    model.on_test_start()
    model.test_step(
        {"image": torch.zeros(1, 1, 1, 3), "segmentation": torch.tensor([[[[0, 1, 2]]]])},
        0,
    )
    assert model.test_confusion.tolist() == [[1, 0, 0], [0, 0, 1], [0, 0, 1]]
