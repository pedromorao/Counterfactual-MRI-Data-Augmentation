import argparse
import os

from cf_mri.utils.constants import CUDA_VISIBLE_DEVICES
from cf_mri.utils.profile import add_config_args, config_from_args, run_name_for, uses_segmented_patients
from cf_mri.utils.tracking import fit_with_checkpoint, log_run_metadata, make_logger, resolve_continue

os.environ["CUDA_VISIBLE_DEVICES"] = CUDA_VISIBLE_DEVICES

from lightning.pytorch import Trainer
from lightning.pytorch.callbacks import ModelCheckpoint

from cf_mri.pl_modules.DukePreMRI import DukePreMRI
from cf_mri.pl_models.FeaturesPredModel import FeaturesPredModel

parser = argparse.ArgumentParser()
add_config_args(parser)
args = parser.parse_args()
config = config_from_args(args)
local = uses_segmented_patients(config)
stage = config["feature_pred"]
splits = config["splits"]

datamodule = DukePreMRI(
    batch_size=stage["batch_size"],
    train_ratio=splits["train"],
    val_ratio=splits["val"],
    test_ratio=splits["test"],
    features=config["features"],
    only_without_segmentation=not local,
    only_with_segmentation=local,
    cache_rate=config.get("cache_rate", 1.0),
    subset=config.get("_subset", 1.0),
    spatial_size=tuple(config["spatial_size"]),
    percentile_norm=tuple(config["percentile_norm"]),
    clip_intensity=config["clip_intensity"],
)
datamodule.prepare_data()

model = FeaturesPredModel(
    model_hparams={"batch_size": datamodule.batch_size, "spatial_size": tuple(config["spatial_size"])},
    optimizer_name="Adam",
    optimizer_hparams={"lr": stage["lr"], "weight_decay": stage["weight_decay"]},
    features_dims=datamodule.features_dims,
    features_labels=datamodule.features_labels,
    features_scale=datamodule.features_scale,
    catg_features_weights=datamodule.catg_classes_weights,
)

experiment = "predictor"
resume = resolve_continue(experiment) if args.continue_run else None
logger = make_logger(
    experiment,
    run_name=None if resume else run_name_for(config, "predictor"),
    run_id=None if resume is None else resume["run_id"],
)
if resume is None:
    log_run_metadata(logger, config, "predictor")
else:
    print(f"Continuing {resume['run_name']} from {resume['checkpoint']}")
checkpoint_callback = ModelCheckpoint(monitor="val/loss", mode="min", save_last=True, save_top_k=1, save_on_exception=True)

trainer = Trainer(
    max_epochs=stage["max_epochs"],
    callbacks=[checkpoint_callback],
    logger=logger,
    log_every_n_steps=10,
    precision=stage.get("precision", "32-true"),
    accumulate_grad_batches=stage.get("accumulate_grad_batches", 1),
)
fit_with_checkpoint(
    trainer,
    model,
    datamodule,
    logger,
    checkpoint_callback,
    "predictor",
    register=not config.get("_smoke"),
    ckpt_path=None if resume is None else resume["checkpoint"],
)
trainer.test(model=model, datamodule=datamodule)
