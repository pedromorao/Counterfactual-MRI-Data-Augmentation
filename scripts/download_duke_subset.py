"""Download Duke pre-contrast DICOMs.

Default: the 100 patients that already have segmentations.
`--subset all`: every patient in the mapping table, still pre-contrast only.
"""

import argparse
import csv
import io
import time
import zipfile
from pathlib import Path
from urllib.request import urlopen

from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]


def data_root() -> Path:
    env_path = REPO_ROOT / ".env"
    if env_path.is_file():
        for raw in env_path.read_text().splitlines():
            line = raw.strip()
            if line.startswith("DATA_ROOT="):
                return Path(line.split("=", 1)[1].strip().strip('"').strip("'")).expanduser().resolve()
    return (REPO_ROOT / "data").resolve()

COLLECTION_PREFIX = "Duke-Breast-Cancer-MRI/"
DOWNLOAD_URL = "https://services.cancerimagingarchive.net/nbia-api/services/v1/getImage?SeriesInstanceUID={uid}&NewFileNames=Yes"


def patient_ids(segmentation_dir: Path) -> list[str]:
    return sorted(path.name.split(".")[0] for path in segmentation_dir.glob("Breast_MRI_*.nii.gz"))


def all_pre_patient_ids(mapping_csv: Path) -> list[str]:
    wanted: set[str] = set()
    with mapping_csv.open(newline="") as handle:
        for row in csv.DictReader(handle):
            parts = row["original_path_and_filename"].split("/")
            if len(parts) >= 4 and parts[2] == "pre":
                wanted.add(parts[1])
    return sorted(wanted)


def pre_series(mapping_csv: Path, wanted: set[str]) -> dict[str, list[dict[str, str]]]:
    grouped: dict[str, list[dict[str, str]]] = {patient_id: [] for patient_id in wanted}
    with mapping_csv.open(newline="") as handle:
        for row in csv.DictReader(handle):
            original = row["original_path_and_filename"]
            parts = original.split("/")
            if len(parts) < 4 or parts[2] != "pre" or parts[1] not in wanted:
                continue
            grouped[parts[1]].append(row)
    for patient_id, rows in grouped.items():
        rows.sort(key=lambda row: row["descriptive_path"])
        if not rows:
            raise RuntimeError(f"No pre-contrast rows for {patient_id}")
    return grouped


def series_uid(rows: list[dict[str, str]]) -> str:
    uids = {row["classic_path"].split("/")[-2] for row in rows}
    if len(uids) != 1:
        raise RuntimeError(f"Expected one series UID, found {sorted(uids)}")
    return uids.pop()


def destination(root: Path, descriptive_path: str) -> Path:
    relative = descriptive_path
    if relative.startswith(COLLECTION_PREFIX):
        relative = relative[len(COLLECTION_PREFIX) :]
    return root / "Duke-Breast-Cancer-MRI" / relative


def series_complete(root: Path, rows: list[dict[str, str]]) -> bool:
    return all(destination(root, row["descriptive_path"]).is_file() for row in rows)


def download_zip(uid: str, attempts: int = 4) -> bytes:
    url = DOWNLOAD_URL.format(uid=uid)
    last_error = None
    for attempt in range(1, attempts + 1):
        try:
            with urlopen(url, timeout=180) as response:
                return response.read()
        except Exception as error:  # noqa: BLE001 - retry any transient download failure
            last_error = error
            time.sleep(attempt * 2)
    raise RuntimeError(f"Failed to download series {uid}") from last_error


def write_series(root: Path, rows: list[dict[str, str]], payload: bytes) -> None:
    rows_by_name = {}
    for row in rows:
        name = row["classic_path"].split("/")[-1]
        if name in rows_by_name:
            raise RuntimeError(f"Duplicate classic filename {name}")
        rows_by_name[name] = row
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        members = [name for name in archive.namelist() if name.lower().endswith(".dcm")]
        if len(members) != len(rows):
            raise RuntimeError(
                f"Series {series_uid(rows)} has {len(members)} DICOMs, mapping has {len(rows)}"
            )
        seen = set()
        for member in members:
            filename = Path(member).name
            row = rows_by_name.get(filename)
            if row is None:
                raise RuntimeError(f"Zip member {filename} is not in the mapping")
            if filename in seen:
                raise RuntimeError(f"Duplicate zip member {filename}")
            seen.add(filename)
            target = destination(root, row["descriptive_path"])
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(member))
        missing = set(rows_by_name) - seen
        if missing:
            raise RuntimeError(f"Mapping filenames missing from the zip: {sorted(missing)}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download Duke pre-contrast DICOMs.")
    parser.add_argument(
        "--subset",
        choices=("segmented", "all"),
        default="segmented",
        help="segmented: 100 patients with masks. all: every patient in the mapping table.",
    )
    return parser.parse_args(argv)


def download_subset(
    root: Path,
    subset: str = "segmented",
    fetch=download_zip,
) -> list[str]:
    manifest = root / "duke_pre"
    mapping = root / "zenodo" / "unpacked" / "datasets" / "Breast-Cancer-MRI-filepath_filename-mapping.csv"
    if subset == "all":
        wanted = all_pre_patient_ids(mapping)
    elif subset == "segmented":
        segmentations = root / "zenodo" / "unpacked" / "segmentation_files"
        wanted = patient_ids(segmentations)
    else:
        raise ValueError(f"Unknown subset {subset!r}")
    grouped = pre_series(mapping, set[str](wanted))

    print(f"Downloading pre-contrast series for {len(wanted)} patients into {manifest}")
    for patient_id in tqdm(wanted, desc=f"download {subset}", unit="patient"):
        rows = grouped[patient_id]
        if series_complete(manifest, rows):
            continue
        write_series(manifest, rows, fetch(series_uid(rows)))
    return wanted


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    download_subset(data_root(), subset=args.subset)


if __name__ == "__main__":
    main()
