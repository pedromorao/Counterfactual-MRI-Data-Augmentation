import argparse
import os

from cf_mri.utils.constants import CUDA_VISIBLE_DEVICES, SEGMENTATION_CHECKPOINT_PATH
from cf_mri.utils.profile import add_config_args, config_from_args, run_name_for
from cf_mri.utils.tracking import log_run_metadata, make_logger, resolve_checkpoint

os.environ["CUDA_VISIBLE_DEVICES"] = CUDA_VISIBLE_DEVICES

from lightning.pytorch import Trainer

from cf_mri.pl_modules.DukePreMRI import DukePreMRI
from cf_mri.pl_models.UNet_Segmentation import UNet_Segmentation

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", default=SEGMENTATION_CHECKPOINT_PATH)
add_config_args(parser)
args = parser.parse_args()
args.checkpoint = resolve_checkpoint(args.checkpoint)
config = config_from_args(args)
stage = config["segmentation"]
splits = config["splits"]

datamodule = DukePreMRI(
    batch_size=stage["batch_size"],
    train_ratio=splits["seg_train"],
    val_ratio=splits["seg_val"],
    test_ratio=splits["seg_test"],
    with_segmentation=True,
    only_with_segmentation=True,
    only_without_segmentation=False,
    from_manufacturer="GE MEDICAL SYSTEMS",
    cache_rate=config.get("cache_rate", 1.0),
    subset=config.get("_subset", 1.0),
    spatial_size=tuple(config["spatial_size"]),
    percentile_norm=tuple(config["percentile_norm"]),
    clip_intensity=config["clip_intensity"],
)
datamodule.prepare_data()
if not datamodule.test_files:
    # The segmentation split keeps every labeled slice in train or val.
    datamodule.test_files = datamodule.val_files + datamodule.train_files

model = UNet_Segmentation.load_from_checkpoint(args.checkpoint)
model.eval()

logger = make_logger("segmentation-eval", run_name=run_name_for(config, "segmentation-eval"))
log_run_metadata(logger, config, "segmentation-eval")
trainer = Trainer(logger=logger, precision=stage.get("precision", "32-true"))
trainer.test(model=model, datamodule=datamodule, ckpt_path=args.checkpoint)
