import argparse
import os

from cf_mri.utils.constants import CUDA_VISIBLE_DEVICES, FEATURE_MOD_CHECKPOINT_PATH
from cf_mri.utils.profile import add_config_args, config_from_args, uses_segmented_patients
from cf_mri.utils.tracking import resolve_checkpoint

os.environ["CUDA_VISIBLE_DEVICES"] = CUDA_VISIBLE_DEVICES

from cf_mri.utils.generate_aug_images import generate_aug_images

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", default=None, help="File, MLflow URI, or run id of the diffusion model")
parser.add_argument("--manufacturer", default="SIEMENS", choices=["SIEMENS", "GE MEDICAL SYSTEMS"])
add_config_args(parser)
args = parser.parse_args()
config = config_from_args(args)
augmentation = config["augmentation"]

default_checkpoint = "models:/diffusion@current" if uses_segmented_patients(config) else FEATURE_MOD_CHECKPOINT_PATH
reference = "GE MEDICAL SYSTEMS" if args.manufacturer == "SIEMENS" else "SIEMENS"

generate_aug_images(
    manufacturer_to_aug=args.manufacturer,
    reference_manufacturer=reference,
    gs=augmentation["guidance_scale"],
    steps=augmentation["steps"],
    aug_ratio=augmentation["aug_ratio"],
    batch_size=config["feature_mod"]["batch_size"],
    cache_rate=config.get("cache_rate", 1.0),
    subset=config.get("_subset", 1.0),
    checkpoint=resolve_checkpoint(args.checkpoint or default_checkpoint),
    spatial_size=tuple(config["spatial_size"]),
    percentile_norm=tuple(config["percentile_norm"]),
    clip_intensity=config["clip_intensity"],
)
