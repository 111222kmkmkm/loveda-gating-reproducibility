"""Downloads, MD5-verifies (against official TorchGeo/Zenodo hashes), and extracts LoveDA Train.zip & Val.zip."""

from __future__ import annotations

import argparse
import hashlib
import sys
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

OFFICIAL_SPECS = {
    "Train.zip": {
        "url": "https://zenodo.org/records/5706578/files/Train.zip?download=1",
        "md5": "de2b196043ed9b4af1690b3f9a7d558f",
    },
    "Val.zip": {
        "url": "https://zenodo.org/records/5706578/files/Val.zip?download=1",
        "md5": "84cae2577468ff0b5386758bb386d31d",
    },
}


def compute_md5(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    existing = part.stat().st_size if part.is_file() else 0

    headers = {}
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"

    with requests.get(url, headers=headers, stream=True, timeout=60, allow_redirects=True) as r:
        if existing > 0 and r.status_code == 200:
            # Server ignored Range; restart from 0
            existing = 0
            mode = "wb"
        elif r.status_code in (200, 206):
            mode = "ab" if existing > 0 and r.status_code == 206 else "wb"
        else:
            r.raise_for_status()

        total = int(r.headers.get("Content-Length", 0))
        total_size = existing + total if total > 0 else None

        with part.open(mode) as f, tqdm(
            total=total_size,
            initial=existing,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc=dest.name,
        ) as pbar:
            for chunk in r.iter_content(chunk_size=4 * 1024 * 1024):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))

    part.replace(dest)


def extract_zip(zip_path: Path, target_dir: Path) -> None:
    print(f"Extracting {zip_path.name} -> {target_dir} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(target_dir)
    print(f"Extracted {zip_path.name} successfully.")


def main() -> None:
    p = argparse.ArgumentParser(description="Download, MD5-verify, and extract official LoveDA Train.zip & Val.zip.")
    from attn_rs_lab.paths import DEFAULT_DATA_ROOT

    p.add_argument("--data-root", type=str, default=str(DEFAULT_DATA_ROOT))
    p.add_argument("--train-url", type=str, default=OFFICIAL_SPECS["Train.zip"]["url"])
    p.add_argument("--val-url", type=str, default=OFFICIAL_SPECS["Val.zip"]["url"])
    p.add_argument("--skip-md5", action="store_true")
    p.add_argument("--keep-zips", action="store_true", default=True)
    args = p.parse_args()

    data_root = Path(args.data_root)
    data_root.mkdir(parents=True, exist_ok=True)
    url_map = {"Train.zip": args.train_url, "Val.zip": args.val_url}

    for fname in ("Train.zip", "Val.zip"):
        expected_md5 = OFFICIAL_SPECS[fname]["md5"]
        zip_path = data_root / fname
        folder_name = fname.replace(".zip", "")

        if (data_root / folder_name / "Urban" / "images_png").is_dir() and (
            data_root / folder_name / "Rural" / "images_png"
        ).is_dir():
            print(f"[SKIP] {folder_name} already extracted under {data_root}")
            continue

        if not zip_path.is_file():
            print(f"Downloading {fname} from {url_map[fname]} ...")
            download_file(url_map[fname], zip_path)

        if not args.skip_md5:
            print(f"Verifying MD5 for {fname} ...")
            actual = compute_md5(zip_path)
            if actual != expected_md5:
                raise ValueError(
                    f"MD5 mismatch for {fname}: got {actual}, expected official Zenodo MD5 {expected_md5}."
                )
            print(f"  MD5 OK: {actual}")

        extract_zip(zip_path, data_root)


if __name__ == "__main__":
    main()
