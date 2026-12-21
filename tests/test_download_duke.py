import csv
import io
import sys
import zipfile
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import download_duke_subset as download


def _write_mapping(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["original_path_and_filename", "classic_path", "descriptive_path"],
        )
        writer.writeheader()
        writer.writerows(rows)


def _row(patient: str, series: str, slice_no: int, uid: str) -> dict[str, str]:
    descriptive_id = patient.replace("_", "")
    return {
        "original_path_and_filename": f"DICOM_Images/{patient}/{series}/{patient}_{series}_{slice_no:03d}.dcm",
        "classic_path": f"Duke-Breast-Cancer-MRI/{patient}/study/{uid}/1-{slice_no:03d}.dcm",
        "descriptive_path": (
            f"Duke-Breast-Cancer-MRI/{descriptive_id}/study/{series}/1-{slice_no:03d}.dcm"
        ),
    }


def _zip_bytes(count: int) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        # Reverse order so a sorted zip walk cannot accidentally match slice order.
        for slice_no in range(count, 0, -1):
            archive.writestr(f"1-{slice_no:03d}.dcm", f"slice-{slice_no}".encode())
    return buffer.getvalue()


@pytest.fixture
def fake_root(tmp_path: Path) -> Path:
    mapping = tmp_path / "zenodo" / "unpacked" / "datasets" / "Breast-Cancer-MRI-filepath_filename-mapping.csv"
    _write_mapping(
        mapping,
        [
            _row("Breast_MRI_001", "pre", 1, "uid-001"),
            _row("Breast_MRI_001", "pre", 2, "uid-001"),
            _row("Breast_MRI_001", "post", 1, "uid-001-post"),
            _row("Breast_MRI_002", "pre", 1, "uid-002"),
        ],
    )
    segmentations = tmp_path / "zenodo" / "unpacked" / "segmentation_files"
    segmentations.mkdir(parents=True)
    (segmentations / "Breast_MRI_001.nii.gz").write_bytes(b"mask")
    return tmp_path


def test_default_subset_is_segmented():
    assert download.parse_args([]).subset == "segmented"
    assert download.parse_args(["--subset", "all"]).subset == "all"


def test_segmented_subset_skips_unsegmented_and_post_contrast(fake_root: Path):
    fetched: list[str] = []

    def fetch(uid: str) -> bytes:
        fetched.append(uid)
        return _zip_bytes(2 if uid == "uid-001" else 1)

    wanted = download.download_subset(fake_root, subset="segmented", fetch=fetch)

    assert wanted == ["Breast_MRI_001"]
    assert fetched == ["uid-001"]
    written = list((fake_root / "duke_pre").rglob("*.dcm"))
    assert len(written) == 2
    assert all("BreastMRI001" in str(path) for path in written)
    first = next(path for path in written if path.name == "1-001.dcm")
    second = next(path for path in written if path.name == "1-002.dcm")
    assert first.read_bytes() == b"slice-1"
    assert second.read_bytes() == b"slice-2"


def test_all_subset_downloads_every_pre_contrast_patient(fake_root: Path):
    fetched: list[str] = []

    def fetch(uid: str) -> bytes:
        fetched.append(uid)
        return _zip_bytes(2 if uid == "uid-001" else 1)

    wanted = download.download_subset(fake_root, subset="all", fetch=fetch)

    assert wanted == ["Breast_MRI_001", "Breast_MRI_002"]
    assert fetched == ["uid-001", "uid-002"]
    assert len(list((fake_root / "duke_pre").rglob("*.dcm"))) == 3


def test_complete_series_are_not_downloaded_again(fake_root: Path):
    download.download_subset(fake_root, subset="all", fetch=lambda uid: _zip_bytes(2 if uid == "uid-001" else 1))

    def fetch(_uid: str) -> bytes:
        raise AssertionError("should not download a series that is already complete")

    download.download_subset(fake_root, subset="all", fetch=fetch)
