.PHONY: sync download download-all build train-predictor train-diffusion train-diffusion-resume aug train-seg test-diffusion eval-feature-mod eval-seg mlflow-ui test

PROFILE ?= default
CONFIG ?=
MAX_EPOCHS ?=
SUBSET ?=
CONTINUE ?=

CONTINUE_ARGS = $(if $(CONTINUE),--continue,)
RUN_ARGS = $(if $(CONFIG),--config $(CONFIG),--profile $(PROFILE)) $(if $(MAX_EPOCHS),--max-epochs $(MAX_EPOCHS),) $(if $(SUBSET),--subset $(SUBSET),) $(CONTINUE_ARGS)

sync:
	uv sync

download:
	uv run python scripts/download_duke_subset.py

download-all:
	uv run python scripts/download_duke_subset.py --subset all

build:
	uv run python scripts/build_dataset.py $(if $(CONFIG),--config $(CONFIG),--profile $(PROFILE))

train-predictor:
	uv run python scripts/train_feature_pred_model.py $(RUN_ARGS)

train-diffusion:
	uv run python scripts/train_feature_mod_model.py $(RUN_ARGS)

test-diffusion:
	uv run python scripts/train_feature_mod_model.py $(RUN_ARGS) --test-only

train-diffusion-resume:
	uv run python scripts/train_feature_mod_model.py --resume $(RUN_ARGS)

aug:
	uv run python scripts/generate_aug.py $(RUN_ARGS)

train-seg:
	uv run python scripts/train_seg_model.py $(RUN_ARGS) $(if $(NO_AUG),--no-aug,) $(if $(AUG_RATIO),--aug-ratio $(AUG_RATIO),)

eval-feature-mod:
	uv run python scripts/test_checkpoints.py $(RUN_ARGS)

eval-seg:
	uv run python scripts/test_checkpoints_segmentation.py $(RUN_ARGS)

mlflow-ui:
	MLFLOW_DISABLE_AGENT_HINT=1 uv run python -c "import os, subprocess; from cf_mri.utils.env import REPO_ROOT; from cf_mri.utils.tracking import configure_tracking; uri = configure_tracking(); root = os.environ.get('MLFLOW_ARTIFACT_ROOT'); root = str((REPO_ROOT / root).resolve()) if root else str(REPO_ROOT / 'mlartifacts'); raise SystemExit(subprocess.call(['mlflow', 'ui', '--backend-store-uri', uri, '--default-artifact-root', root, '--host', '127.0.0.1', '--port', '5000']))"

test:
	uv run pytest
