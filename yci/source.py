"""Installation and integrity checks for the original Kaggle India members."""
from pathlib import Path
import json
import shutil
import tempfile
import time
import urllib.request
import zipfile

from filelock import FileLock

from .io import atomic_json, digest, fingerprint, read_json, write_json

DOWNLOAD = ("https://www.kaggle.com/api/v1/datasets/download/datasnaek/"
            "youtube-new?datasetVersionNumber=115")
HASHES = {
    "INvideos.csv": "008313f3feb80dc94cbd3112437dfc9b4ab6a5c7bd5c892ab3c85e6582137b29",
    "IN_category_id.json": "f857cd2b580ebe12e5b290f331fe2aac21ae4200ced4c9e03a317de47100752f",
}
SOURCE = {"dataset": "datasnaek/youtube-new", "version": 115, "hashes": HASHES}
DATASET_ID = fingerprint(SOURCE)
COMPLETION = {"dataset_id": DATASET_ID, **SOURCE}
ARCHIVE_LIMIT = 600_000_000
MEMBER_LIMITS = {"INvideos.csv": 85_000_000, "IN_category_id.json": 150_000}


class DatasetIntegrityError(ValueError):
    pass


def verify_members(directory):
    for member, expected in HASHES.items():
        path = directory / member
        if (not path.is_file() or path.stat().st_size > MEMBER_LIMITS[member]
                or digest(path) != expected):
            raise DatasetIntegrityError(f"Pinned SHA-256 mismatch or missing member: {member}")


def resolve_dataset(path):
    root = path.parent if path.name == "raw" else path
    try:
        if (path / "complete.json").is_file():
            directory = path
        else:
            pointer = read_json(root / "current.json")
            if pointer != {"dataset_id": DATASET_ID}:
                raise DatasetIntegrityError("Dataset pointer does not name the pinned release")
            directory = root / "datasets" / DATASET_ID
        if read_json(directory / "complete.json") != COMPLETION:
            raise DatasetIntegrityError("Invalid dataset completion manifest")
        verify_members(directory)
    except DatasetIntegrityError:
        raise
    except (OSError, ValueError, TypeError) as error:
        raise DatasetIntegrityError("Completed India dataset unavailable") from error
    return directory


def bounded_copy(source, target, limit):
    remaining = limit
    with target.open("wb") as output:
        while block := source.read(1024 * 1024):
            remaining -= len(block)
            if remaining < 0:
                raise DatasetIntegrityError("Source size exceeds configured ceiling")
            output.write(block)
        output.flush()


def install_dataset(path, archive_path=None, *, run_id="install"):
    started = time.perf_counter()
    root = path.parent if path.name == "raw" else path
    datasets = root / "datasets"
    datasets.mkdir(parents=True, exist_ok=True)
    complete = datasets / DATASET_ID
    cached_archive = root / "youtube-new-115.zip"
    with FileLock(root / ".install.lock", timeout=180):
        if complete.exists():
            resolve_dataset(complete)
            mode = "verified_cache"
        else:
            with tempfile.TemporaryDirectory(prefix=".dataset-", dir=datasets) as temporary:
                stage = Path(temporary)
                members = stage / "members"
                members.mkdir()
                archive = archive_path or cached_archive
                if archive_path is None and not cached_archive.exists() and all(
                        (path / filename).is_file() for filename in HASHES):
                    verify_members(path)
                    for filename in HASHES:
                        shutil.copyfile(path / filename, members / filename)
                    mode = "verified_local_members"
                else:
                    if archive_path is None and not cached_archive.exists():
                        archive = stage / "download.zip"
                        with urllib.request.urlopen(DOWNLOAD, timeout=90) as response:
                            bounded_copy(response, archive, ARCHIVE_LIMIT)
                        mode = "download"
                    else:
                        mode = "local_archive"
                    if archive.stat().st_size > ARCHIVE_LIMIT:
                        raise DatasetIntegrityError("Archive exceeds configured ceiling")
                    with zipfile.ZipFile(archive) as source:
                        for filename, limit in MEMBER_LIMITS.items():
                            matches = [info for info in source.infolist() if info.filename == filename]
                            if len(matches) != 1 or matches[0].file_size > limit:
                                raise DatasetIntegrityError(f"Missing, duplicate or oversized member: {filename}")
                            with source.open(matches[0]) as handle:
                                bounded_copy(handle, members / filename, limit)
                verify_members(members)
                if mode == "download":
                    archive.replace(cached_archive)
                write_json(members / "complete.json", COMPLETION)
                members.rename(complete)
        print(json.dumps({"stage": "download", "run_id": run_id, "mode": mode,
                          "duration_seconds": round(time.perf_counter() - started, 3),
                          "dataset_id": DATASET_ID, "verified_members": len(HASHES)}), flush=True)
        atomic_json(root / "current.json", {"dataset_id": DATASET_ID})
    return complete
