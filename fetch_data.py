"""Install the pinned India dataset from verified cache, a local ZIP, or Kaggle."""
import argparse
import json
from pathlib import Path
from uuid import uuid4
import traceback

from yci.source import install_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--archive", type=Path, help="Original Kaggle dataset ZIP")
    args = parser.parse_args()
    run_id = uuid4().hex
    try:
        install_dataset(args.data_dir, args.archive, run_id=run_id)
    except Exception as error:
        print(json.dumps({"stage": "dataset_install", "run_id": run_id, "status": "failed",
                          "error": type(error).__name__}), flush=True)
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
