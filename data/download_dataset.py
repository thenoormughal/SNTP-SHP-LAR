
from pathlib import Path
import requests
from tqdm import tqdm

RAW_DIR = Path(__file__).resolve().parent / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

BASE_URL = "https://snap.stanford.edu/data/"

FILES = [
    "soc-redditHyperlinks-body.tsv",
    "soc-redditHyperlinks-title.tsv",
]

for filename in FILES:
    destination = RAW_DIR / filename
    temporary = destination.with_suffix(".part")

    print(f"\nDownloading: {filename}")

    with requests.get(
        BASE_URL + filename,
        stream=True,
        timeout=(30, 120)
    ) as response:
        response.raise_for_status()

        total = int(response.headers.get("content-length", 0))

        with open(temporary, "wb") as file, tqdm(
            total=total or None,
            unit="B",
            unit_scale=True,
            desc=filename
        ) as progress:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    file.write(chunk)
                    progress.update(len(chunk))

    if total and temporary.stat().st_size != total:
        raise RuntimeError("Incomplete download")

    with temporary.open("r", encoding="utf-8") as file:
        header = file.readline()

    if "SOURCE_SUBREDDIT" not in header:
        raise RuntimeError("Invalid dataset header")

    temporary.replace(destination)

    print(f"Saved: {destination}")
    print(f"Size: {destination.stat().st_size / 1024**2:.2f} MB")

print("\nAll datasets downloaded successfully!")
