from argparse import ArgumentParser, Namespace
from datetime import datetime
from pathlib import Path

import yaml

from cf_mri.utils.env import REPO_ROOT


def load_config(profile: str = "default", config: str | None = None) -> dict:
    if config:
        path = Path(config)
        if not path.is_file():
            path = Path(REPO_ROOT) / config
    else:
        path = Path(REPO_ROOT) / "configs" / f"{profile}.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"Config not found: {path}")
    with path.open() as handle:
        loaded = yaml.safe_load(handle)
    if not isinstance(loaded, dict):
        raise ValueError(f"{path} does not contain a mapping")
    loaded["_config_path"] = str(path.resolve())
    return loaded


def uses_segmented_patients(profile: dict) -> bool:
    return profile.get("patient_subset") == "segmented"


def run_name_for(config: dict, name: str) -> str:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    labeled = f"{name}-{stamp}"
    return f"smoke-{labeled}" if config.get("_smoke") else labeled


def add_config_args(parser: ArgumentParser) -> None:
    parser.add_argument("--profile", default="default", help="Name of configs/<profile>.yaml")
    parser.add_argument("--config", default=None, help="Path to a YAML config file")
    parser.add_argument("--max-epochs", type=int, default=None, help="Override the config epoch count")
    parser.add_argument("--subset", type=float, default=1.0, help="Fraction of slices to keep")
    parser.add_argument(
        "--continue",
        dest="continue_run",
        action="store_true",
        help="Continue the newest last.ckpt for this stage.",
    )


def config_from_args(args: Namespace) -> dict:
    config = load_config(profile=args.profile, config=args.config)
    if args.max_epochs is not None:
        for section in ("feature_pred", "feature_mod", "segmentation"):
            if section in config:
                config[section]["max_epochs"] = args.max_epochs
    config["_subset"] = args.subset
    shortened = args.max_epochs is not None and not getattr(args, "continue_run", False)
    config["_smoke"] = shortened or args.subset < 1
    return config
