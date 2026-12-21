from pathlib import Path

import pytest
import torch

from cf_mri.pl_models.FeaturesModModel import FeaturesModModel
from cf_mri.pl_models.FeaturesPredModel import FeaturesPredModel
from cf_mri.pl_models.UNet_Segmentation import UNet_Segmentation
from cf_mri.utils.constants import (
    FEATURE_MOD_CHECKPOINT_PATH,
    FEATURE_PRED_CHECKPOINT_PATH,
    SEGMENTATION_CHECKPOINT_PATH,
)


_ZENODO_CHECKPOINTS = (
    FEATURE_PRED_CHECKPOINT_PATH,
    FEATURE_MOD_CHECKPOINT_PATH,
    SEGMENTATION_CHECKPOINT_PATH,
)


@pytest.mark.skipif(
    not all(Path(path).is_file() for path in _ZENODO_CHECKPOINTS),
    reason="Zenodo checkpoints are not on this machine",
)
@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="The Zenodo diffusion checkpoint uses flash attention and needs CUDA",
)
def test_zenodo_checkpoints_load_and_run_forward():
    image = torch.zeros(1, 1, 224, 224)
    predictor = FeaturesPredModel.load_from_checkpoint(FEATURE_PRED_CHECKPOINT_PATH, map_location="cpu")
    diffusion = FeaturesModModel.load_from_checkpoint(FEATURE_MOD_CHECKPOINT_PATH, map_location="cpu")
    segmentation = UNet_Segmentation.load_from_checkpoint(SEGMENTATION_CHECKPOINT_PATH, map_location="cpu")

    predictor.eval()
    diffusion.eval()
    segmentation.eval()
    with torch.no_grad():
        assert predictor(image).ndim == 2
        assert segmentation(image).shape[1] == 3
        assert diffusion.hparams.model_hparams["spatial_size"] == (224, 224) or list(
            diffusion.hparams.model_hparams["spatial_size"]
        ) == [224, 224]
        assert diffusion.scheduler.percentile_norm == (10, 99)
        assert diffusion.scheduler.clip_intensity is False


def test_diffusion_sampling_uses_scheduler_percentiles():
    from monai.transforms import ScaleIntensityRangePercentiles

    from cf_mri.pl_models.FeaturesModModel import Modified_DDPMScheduler

    scheduler = Modified_DDPMScheduler(num_train_timesteps=10, schedule="cosine", prediction_type="epsilon")
    sample = torch.linspace(-1, 2, 16).reshape(1, 1, 4, 4)
    model_output = torch.zeros_like(sample)
    timestep = 3
    alpha_prod_t = scheduler.alphas_cumprod[timestep]
    beta_prod_t = 1 - alpha_prod_t
    raw = (sample - beta_prod_t ** 0.5 * model_output) / alpha_prod_t ** 0.5

    _, default_pred = scheduler.step(model_output, timestep, sample)
    default_expected = ScaleIntensityRangePercentiles(
        lower=10, upper=99, b_min=0.0, b_max=1.0, channel_wise=True, clip=False
    )(raw.clone())
    assert torch.allclose(default_pred, default_expected)

    scheduler.percentile_norm = (0, 100)
    _, custom_pred = scheduler.step(model_output, timestep, sample)
    custom_expected = ScaleIntensityRangePercentiles(
        lower=0, upper=100, b_min=0.0, b_max=1.0, channel_wise=True, clip=False
    )(raw.clone())
    assert torch.allclose(custom_pred, custom_expected)
    assert not torch.allclose(default_pred, custom_pred)


def test_diffusion_model_copies_config_percentiles_to_scheduler():
    model = FeaturesModModel(
        model_hparams={
            "spatial_size": (224, 224),
            "batch_size": 1,
            "features_dim": 4,
            "conditioning": "hybrid",
            "features_dropout": 0.15,
            "with_segmentation": False,
            "segmentation_dropout": 0.0,
            "percentile_norm": (5, 95),
            "clip_intensity": False,
        },
        unet_hprams={
            "spatial_dims": 2,
            "out_channels": 1,
            "num_res_blocks": 2,
            "num_channels": (64, 64, 128, 128, 256, 256),
            "attention_levels": (False, False, True, False, True, False),
            "num_head_channels": 8,
            "transformer_num_layers": 1,
            "use_flash_attention": torch.cuda.is_available(),
        },
        noise_scheduler_hprams={
            "schedule": "cosine",
            "num_train_timesteps": 10,
            "prediction_type": "epsilon",
        },
        optimizer_name="Adam",
        optimizer_hparams={"lr": 1e-4, "weight_decay": 1e-3},
    )
    assert model.scheduler.percentile_norm == (5, 95)
