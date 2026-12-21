import pytest

from build_dataset import nifti_indices_from_locations


def test_nifti_index_follows_slice_location_not_filename():
    locations = {1: 10.0, 2: -5.0, 3: 0.0}
    assert nifti_indices_from_locations(locations) == {2: 0, 3: 1, 1: 2}


def test_duplicate_slice_location_is_rejected():
    with pytest.raises(ValueError, match="duplicate SliceLocation"):
        nifti_indices_from_locations({1: 0.0, 2: 0.0})
