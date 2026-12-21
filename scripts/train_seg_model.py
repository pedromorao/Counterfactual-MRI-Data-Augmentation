import argparse
import os

from cf_mri.utils.constants import CUDA_VISIBLE_DEVICES, FEATURE_MOD_CHECKPOINT_PATH
from cf_mri.utils.profile import add_config_args, config_from_args, run_name_for, uses_segmented_patients
from cf_mri.utils.tracking import fit_with_checkpoint, log_run_metadata, make_logger, resolve_checkpoint, resolve_continue

os.environ["CUDA_VISIBLE_DEVICES"] = CUDA_VISIBLE_DEVICES

from cf_mri.utils.generate_aug_images import generate_aug_images

from lightning.pytorch import Trainer
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from monai.networks.layers.factories import Norm

from cf_mri.pl_models.UNet_Segmentation import UNet_Segmentation
from cf_mri.pl_modules.DukePreMRI import DukePreMRI

parser = argparse.ArgumentParser()
parser.add_argument("--no-aug", action="store_true", help="Train on real slices only.")
parser.add_argument("--aug-ratio", type=float, default=None, help="Fraction of training batches to augment.")
add_config_args(parser)
args = parser.parse_args()
if args.no_aug and args.aug_ratio is not None:
    raise SystemExit("Use --no-aug or --aug-ratio, not both.")
config = config_from_args(args)
stage = config["segmentation"]
splits = config["splits"]
augmentation = config["augmentation"]

batch_size = stage["batch_size"]
steps = augmentation["steps"]
gs = augmentation["guidance_scale"]
aug_ratio = augmentation["aug_ratio"] if args.aug_ratio is None else args.aug_ratio
diffusion_checkpoint = FEATURE_MOD_CHECKPOINT_PATH
if uses_segmented_patients(config):
    diffusion_checkpoint = resolve_checkpoint("models:/diffusion@current")

manufacturers = ["SIEMENS", "GE MEDICAL SYSTEMS"]
references = ["GE MEDICAL SYSTEMS", "SIEMENS"]
resume = resolve_continue("segmentation") if args.continue_run else None
resume_manufacturer = None
if resume is not None:
    resume_manufacturer = next((name for name in manufacturers if name in resume["run_name"]), None)
    if resume_manufacturer is None:
        raise SystemExit(f"Could not tell which manufacturer run {resume['run_name']} belongs to.")
    print(f"Continuing {resume['run_name']} from {resume['checkpoint']}")

for manufacturer_to_aug, reference_manufacturer in zip(manufacturers, references):
    if resume_manufacturer is not None and manufacturer_to_aug != resume_manufacturer:
        if manufacturers.index(manufacturer_to_aug) < manufacturers.index(resume_manufacturer):
            continue
        resume = None
    if not args.no_aug:
        generate_aug_images(
            manufacturer_to_aug=manufacturer_to_aug,
            reference_manufacturer=reference_manufacturer,
            gs=gs,
            steps=steps,
            aug_ratio=aug_ratio,
            batch_size=config["feature_mod"]["batch_size"],
            cache_rate=config.get("cache_rate", 1.0),
            subset=config.get("_subset", 1.0),
            checkpoint=diffusion_checkpoint,
            spatial_size=tuple(config["spatial_size"]),
            percentile_norm=tuple(config["percentile_norm"]),
            clip_intensity=config["clip_intensity"],
        )

    datamodule = DukePreMRI(
        batch_size=batch_size,
        train_ratio=splits["seg_train"],
        val_ratio=splits["seg_val"],
        test_ratio=splits["seg_test"],
        from_manufacturer=manufacturer_to_aug,
        with_segmentation=True,
        only_with_segmentation=True,
        only_without_segmentation=False,
        use_aug=not args.no_aug,
        cache_rate=config.get("cache_rate", 1.0),
        subset=config.get("_subset", 1.0),
        spatial_size=tuple(config["spatial_size"]),
        percentile_norm=tuple(config["percentile_norm"]),
        clip_intensity=config["clip_intensity"],
    )
    datamodule.prepare_data()

    model = UNet_Segmentation(
        model_hparams={
            "batch_size": datamodule.batch_size,
            "spatial_size": tuple(config["spatial_size"]),
            "loss": "dice",
            "include_background": True,
            "weights": None,
            "aug_ratio": aug_ratio if datamodule.use_aug else None,
        },
        unet_hprams={
            "spatial_dims": 2,
            "in_channels": 1,
            "out_channels": 3,
            "channels": tuple(stage["channels"]),
            "strides": (2, 2, 2, 2, 2),
            "num_res_units": 2,
            "dropout": 0,
            "norm": Norm.BATCH,
        },
        optimizer_name="Adam",
        optimizer_hparams={"lr": stage["lr"], "weight_decay": stage["weight_decay"]},
    )

    aug_label = "noaug" if args.no_aug else f"steps{steps}-gs{gs}-aug{aug_ratio:g}"
    run_name = run_name_for(config, f"{manufacturer_to_aug}-{aug_label}")
    continuing = resume is not None and manufacturer_to_aug == resume_manufacturer
    logger = make_logger(
        "segmentation",
        run_name=None if continuing else run_name,
        run_id=resume["run_id"] if continuing else None,
    )
    if not continuing:
        log_run_metadata(logger, config, "segmentation")
    checkpoint_callback = ModelCheckpoint(monitor="val/loss", mode="min", save_last=True, save_top_k=1, save_on_exception=True)
    early_stopping = EarlyStopping(monitor="val/loss", patience=25, verbose=False, mode="min")

    trainer = Trainer(
        max_epochs=stage["max_epochs"],
        callbacks=[checkpoint_callback, early_stopping],
        logger=logger,
        log_every_n_steps=25,
        check_val_every_n_epoch=1,
        precision=stage.get("precision", "32-true"),
        accumulate_grad_batches=stage.get("accumulate_grad_batches", 1),
    )
    fit_with_checkpoint(
        trainer,
        model,
        datamodule,
        logger,
        checkpoint_callback,
        "segmentation",
        register=not config.get("_smoke"),
        ckpt_path=resume["checkpoint"] if continuing else None,
    )
    trainer.test(model=model, datamodule=datamodule)

    datamodule = DukePreMRI(
        batch_size=batch_size,
        train_ratio=1,
        val_ratio=0,
        test_ratio=0,
        shuffle_train=False,
        from_manufacturer=reference_manufacturer,
        with_segmentation=True,
        only_with_segmentation=True,
        only_without_segmentation=False,
        cache_rate=config.get("cache_rate", 1.0),
        subset=config.get("_subset", 1.0),
        spatial_size=tuple(config["spatial_size"]),
        percentile_norm=tuple(config["percentile_norm"]),
        clip_intensity=config["clip_intensity"],
    )
    datamodule.prepare_data()
    model.eval()

    logger = make_logger("segmentation", run_name=run_name_for(config, f"{reference_manufacturer}-trained-on-{manufacturer_to_aug}"))
    trainer = Trainer(logger=logger)
    datamodule.setup(stage="fit")
    trainer.test(model=model, dataloaders=datamodule.train_dataloader())
