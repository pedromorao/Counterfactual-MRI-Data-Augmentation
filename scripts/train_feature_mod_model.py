import argparse
import os

from cf_mri.utils.constants import CUDA_VISIBLE_DEVICES, FEATURE_MOD_CHECKPOINT_PATH
from cf_mri.utils.profile import add_config_args, config_from_args, run_name_for, uses_segmented_patients
from cf_mri.utils.tracking import fit_with_checkpoint, log_run_metadata, make_logger, resolve_checkpoint, resolve_continue

os.environ["CUDA_VISIBLE_DEVICES"] = CUDA_VISIBLE_DEVICES

import torch
from lightning.pytorch import Trainer
from lightning.pytorch.callbacks import ModelCheckpoint

from cf_mri.pl_modules.DukePreMRI import DukePreMRI
from cf_mri.pl_models.FeaturesModModel import FeaturesModModel

parser = argparse.ArgumentParser()
parser.add_argument("--resume", action="store_true", help="Resume from FEATURE_MOD_CHECKPOINT_PATH")
parser.add_argument("--test-only", action="store_true", help="Skip training and test the newest last.ckpt.")
add_config_args(parser)
args = parser.parse_args()
config = config_from_args(args)
local = uses_segmented_patients(config)
stage = config["feature_mod"]
splits = config["splits"]
augmentation = config["augmentation"]

datamodule = DukePreMRI(
    batch_size=stage["batch_size"],
    test_batch_size=stage.get("test_batch_size", stage["batch_size"] * 4),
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

if args.test_only:
    experiment = "diffusion"
    resume = resolve_continue(experiment)
    model = FeaturesModModel.load_from_checkpoint(resume["checkpoint"])
    model.eval()
    if local:
        model.feature_pred_checkpoint = resolve_checkpoint("models:/predictor@current")
    logger = make_logger(experiment, run_id=resume["run_id"])
    print(f"Testing {resume['run_name']} from {resume['checkpoint']}")
    trainer = Trainer(logger=logger, precision=stage.get("precision", "32-true"))
    trainer.test(model=model, datamodule=datamodule, ckpt_path=resume["checkpoint"])
    raise SystemExit(0)

model = FeaturesModModel(
    model_hparams={
        "spatial_size": tuple(config["spatial_size"]),
        "batch_size": datamodule.batch_size,
        "features_dim": sum(datamodule.features_dims.values()),
        "conditioning": "hybrid",
        "features_dropout": stage["features_dropout"],
        "with_segmentation": datamodule.with_segmentation,
        "segmentation_dropout": 0.0,
        "percentile_norm": tuple(config["percentile_norm"]),
        "clip_intensity": config["clip_intensity"],
    },
    unet_hprams={
        "spatial_dims": 2,
        "out_channels": 1,
        "num_res_blocks": stage["num_res_blocks"],
        "num_channels": tuple(stage["num_channels"]),
        "attention_levels": (False, False, True, False, True, False),
        "num_head_channels": 8,
        "transformer_num_layers": 1,
        "use_flash_attention": torch.cuda.is_available(),
    },
    noise_scheduler_hprams={
        "schedule": stage["schedule"],
        "num_train_timesteps": stage["num_train_timesteps"],
        "prediction_type": "epsilon",
    },
    optimizer_name="Adam",
    optimizer_hparams={"lr": stage["lr"], "weight_decay": stage["weight_decay"]},
    test_params={
        "guidance_scale": augmentation["guidance_scale"],
        "steps": augmentation["steps"],
    },
)

if args.resume and args.continue_run:
    raise SystemExit("Use --resume for the Zenodo checkpoint or --continue for a local run.")

if args.resume:
    model = FeaturesModModel.load_from_checkpoint(FEATURE_MOD_CHECKPOINT_PATH)

if local:
    model.feature_pred_checkpoint = resolve_checkpoint("models:/predictor@current")

experiment = "diffusion"
resume = resolve_continue(experiment) if args.continue_run else None
logger = make_logger(
    experiment,
    run_name=None if resume else run_name_for(config, "diffusion"),
    run_id=None if resume is None else resume["run_id"],
)
if resume is None:
    log_run_metadata(logger, config, "diffusion")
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
    "diffusion",
    register=not config.get("_smoke"),
    ckpt_path=None if resume is None else resume["checkpoint"],
)
trainer.test(model=model, datamodule=datamodule)
