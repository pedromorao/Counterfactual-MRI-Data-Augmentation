import argparse
import os

from cf_mri.utils.constants import CUDA_VISIBLE_DEVICES, FEATURE_MOD_CHECKPOINT_PATH
from cf_mri.utils.profile import add_config_args, config_from_args, uses_segmented_patients
from cf_mri.utils.constants import FEATURE_PRED_CHECKPOINT_PATH
from cf_mri.utils.tracking import log_run_metadata, make_logger, resolve_checkpoint

os.environ["CUDA_VISIBLE_DEVICES"] = CUDA_VISIBLE_DEVICES

from lightning.pytorch import Trainer

from cf_mri.pl_modules.DukePreMRI import DukePreMRI
from cf_mri.pl_models.FeaturesModModel import FeaturesModModel

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", default=None, help="File, MLflow URI, or run id of the diffusion model")
add_config_args(parser)
args = parser.parse_args()
config = config_from_args(args)
local = uses_segmented_patients(config)
stage = config["feature_mod"]
splits = config["splits"]
default_checkpoint = "models:/diffusion@current" if local else FEATURE_MOD_CHECKPOINT_PATH
args.checkpoint = resolve_checkpoint(args.checkpoint or default_checkpoint)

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

for steps, gs in [(steps, gs) for steps in [50, 75] for gs in [3, 5, 7]]:
    model = FeaturesModModel.load_from_checkpoint(args.checkpoint)
    model.eval()
    model.hparams.test_params = {"guidance_scale": gs, "steps": steps}
    if local:
        model.feature_pred_checkpoint = resolve_checkpoint("models:/predictor@current")
    else:
        model.feature_pred_checkpoint = FEATURE_PRED_CHECKPOINT_PATH

    logger = make_logger("diffusion-eval", run_name=f"steps-{steps}-gs-{gs}")
    log_run_metadata(logger, config, "diffusion-eval")
    trainer = Trainer(logger=logger, precision=stage.get("precision", "32-true"))
    trainer.test(model=model, datamodule=datamodule, ckpt_path=args.checkpoint)
