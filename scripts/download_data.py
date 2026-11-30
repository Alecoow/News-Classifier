"""Download the BBC News 5-class dataset from Hugging Face (SetFit/bbc-news).

Fetches the fixed train/test split (1,225 + 1,000 articles) into data/.
Safe to re-run: existing files are skipped.
"""

import json
import urllib.request
from pathlib import Path

DATASET_BASE_URL = "https://huggingface.co/datasets/SetFit/bbc-news/resolve/main"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
FILES = ["train.jsonl", "test.jsonl"]


def download(filename: str) -> None:
    destination = DATA_DIR / filename
    if destination.exists() and destination.stat().st_size > 0:
        print(f"Skipping {filename} (already present)")
        return
    url = f"{DATASET_BASE_URL}/{filename}"
    print(f"Downloading {url} ...")
    with urllib.request.urlopen(url) as response, open(destination, "wb") as handle:
        handle.write(response.read())
    rows = [json.loads(line) for line in destination.read_text().splitlines() if line.strip()]
    print(f"Saved {filename} ({len(rows)} articles)")


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for filename in FILES:
        download(filename)
    print(f"Done. Data lives in {DATA_DIR}")


if __name__ == "__main__":
    main()
