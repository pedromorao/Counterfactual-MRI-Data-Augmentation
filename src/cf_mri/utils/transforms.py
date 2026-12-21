import torch
from monai.transforms import (
    Compose,
    LoadImage,
    EnsureChannelFirst,
    Resize,
    Orientation,
    Lambda,
    Lambdad,
    ScaleIntensityRangePercentilesd,
)
from cf_mri.utils.constants import (
    SPATIAL_SIZE,
    LOWER_PERCENTILE_NORM,
    UPPER_PERCENTILE_NORM,
    WITH_CLIP,
)


def make_transforms(
    spatial_size=SPATIAL_SIZE,
    percentile_norm=(LOWER_PERCENTILE_NORM, UPPER_PERCENTILE_NORM),
    clip_intensity=WITH_CLIP,
    with_segmentation=False,
):
    spatial_size = tuple(spatial_size)
    lower, upper = percentile_norm
    read_img = Compose(
        [
            LoadImage(reader="pydicomreader"),
            EnsureChannelFirst(),
            Resize(spatial_size=spatial_size),
            Orientation(axcodes="RA"),
            Lambda(func=lambda x: torch.as_tensor(x, dtype=torch.float32)),
        ]
    )
    scale_intensity = ScaleIntensityRangePercentilesd(
        keys=["image"],
        lower=lower,
        upper=upper,
        b_min=0.0,
        b_max=1.0,
        clip=clip_intensity,
    )
    if with_segmentation:
        return Compose(
            [
                Lambdad(keys=["image"], func=lambda x: torch.load(x) if ("aug_images" in x) else read_img(x)),
                Lambdad(keys=["segmentation"], func=torch.load),
                scale_intensity,
                Lambdad(keys=["features"], func=lambda x: torch.as_tensor(x, dtype=torch.float32)),
            ]
        )
    return Compose(
        [
            Lambdad(keys=["image"], func=read_img),
            scale_intensity,
            Lambdad(keys=["features"], func=lambda x: torch.as_tensor(x, dtype=torch.float32)),
        ]
    )
