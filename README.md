# Counterfactual MRI Data Augmentation

Counterfactual augmentation of Duke breast MRI, then fat / fibroglandular tissue segmentation.

## Setup

```bash
uv sync
cp .env.example .env
```

Set `DATA_ROOT` in `.env`. The Zenodo bundle belongs under `data/zenodo/unpacked`. Download the local DICOM subset with `make download`. That fetches pre-contrast series for the 100 patients that already have segmentations. `make download-all` fetches pre-contrast series for every mapped patient and is not needed for the local experiment.

Then build the tables and 2D masks:

```bash
make build
```

## Train

Named configs live in `configs/`. `default` is the reference setup for a large GPU and expects the unsegmented patients. `8gb` trains all three stages on the 100 segmented patients, with smaller batches, mixed precision, and gradient accumulation. That is a smaller experiment, not the paper split.

```bash
make train-predictor PROFILE=8gb
make train-diffusion PROFILE=8gb
make train-seg PROFILE=8gb
```

`NO_AUG=1` trains on real slices only. `AUG_RATIO=0.25` augments a quarter of the training batches.

```bash
make train-seg PROFILE=8gb NO_AUG=1
make train-seg PROFILE=8gb AUG_RATIO=0.25
```

A custom file works the same way:

```bash
make train-predictor CONFIG=configs/8gb.yaml
```

`make train-diffusion-resume` loads the Zenodo diffusion checkpoint and trains again.

If a local train is cancelled or aborts, continue the newest `last.ckpt` for that stage:

```bash
make train-predictor PROFILE=8gb CONTINUE=1
make train-diffusion PROFILE=8gb CONTINUE=1
make train-seg PROFILE=8gb CONTINUE=1
```

## Track experiments

```bash
make mlflow-ui
```

Open `http://127.0.0.1:5000`. Each run stores the config, git commit, metrics, plots, and checkpoint. The registry aliases `current` for `predictor`, `diffusion`, and `segmentation`.

## Evaluate

Test the newest local diffusion checkpoint without training. Results log to that same MLflow run. `SUBSET=0.1` keeps 10% of the slices.

```bash
make test-diffusion PROFILE=8gb SUBSET=0.1
make eval-feature-mod PROFILE=8gb
make eval-seg PROFILE=8gb
```

Pass a checkpoint with `--checkpoint` on the underlying scripts. That value can be a file, an MLflow URI such as `models:/diffusion@current`, or a run id. The notebooks in `notebooks/` are analysis and evaluation. `Eval FeatureModModel.ipynb` can point at a config and at Zenodo or MLflow checkpoint paths.
