#!/usr/bin/env python3
"""Download official RCAEval RE2 datasets (RE2-OB, RE2-SS, RE2-TT) with auto-fallback."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import urllib.request
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from easrca.data.loader import parse_case_folder_metadata


def _count_verified_cases(root: Path, systems: list[str]) -> dict[str, int]:
    counts = {s: 0 for s in systems}
    if not root.exists():
        return counts
    for inj in root.rglob("inject_time.txt"):
        cdir = inj.parent
        try:
            sys_name, _, _, _ = parse_case_folder_metadata(cdir)
        except ValueError:
            continue
        if sys_name in counts and any((cdir / fn).exists() for fn in ("metrics.parquet", "metrics.json", "metrics.csv", "data.csv")):
            counts[sys_name] += 1
    return counts


ZENODO_RECORD_ID = "14590730"
ZENODO_ARCHIVES = {
    "re2-ob": f"https://zenodo.org/records/{ZENODO_RECORD_ID}/files/RE2-OB.zip?download=1",
    "re2-ss": f"https://zenodo.org/records/{ZENODO_RECORD_ID}/files/RE2-SS.zip?download=1",
    "re2-tt": f"https://zenodo.org/records/{ZENODO_RECORD_ID}/files/RE2-TT.zip?download=1",
}


def download_via_huggingface(output_dir: Path, systems: list[str]) -> None:
    from huggingface_hub import snapshot_download

    patterns = []
    for sys_name in systems:
        compact = sys_name.replace("-", "")  # re2ob, re2ss, re2tt
        patterns.extend([
            f"{compact}*",
            f"*{compact}*",
            f"{sys_name}*",
            f"*{sys_name}*",
            f"{sys_name.upper()}*",
            f"*{sys_name.upper()}*",
        ])

    print(f"[HF] Downloading phamquiluan/RCAEval ({systems}) into {output_dir} ...")
    snapshot_download(
        repo_id="phamquiluan/RCAEval",
        repo_type="dataset",
        allow_patterns=patterns,
        local_dir=str(output_dir),
    )


def download_via_zenodo(output_dir: Path, systems: list[str]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for sys_name in systems:
        url = ZENODO_ARCHIVES[sys_name]
        zip_path = output_dir / f"{sys_name}.zip"
        print(f"[Zenodo] Downloading {sys_name} from {url} ...")
        urllib.request.urlretrieve(url, zip_path)
        print(f"[Zenodo] Extracting {zip_path} ...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and verify RCAEval RE2 datasets.")
    parser.add_argument("--output-dir", type=str, default="data/rcaeval_re2")
    parser.add_argument(
        "--source",
        choices=["auto", "huggingface", "zenodo"],
        default="auto",
        help="Mirror mode (`auto` tries HuggingFace first and falls back to Zenodo for missing systems).",
    )
    parser.add_argument(
        "--systems",
        nargs="+",
        default=["re2-ob", "re2-ss", "re2-tt"],
        choices=["re2-ob", "re2-ss", "re2-tt"],
    )
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    by_sys = _count_verified_cases(out, args.systems)
    missing_sys = [s for s in args.systems if by_sys.get(s, 0) < 90]

    if not missing_sys:
        print(f"[Skip] All requested RE2 cases already verified in {out}: {by_sys}")
        return

    if args.source in ("auto", "huggingface"):
        try:
            download_via_huggingface(out, missing_sys)
        except Exception as exc:
            print(f"[Warn] HuggingFace download encountered an error: {exc}")
            if args.source == "huggingface":
                raise

    by_sys = _count_verified_cases(out, args.systems)
    still_missing = [s for s in args.systems if by_sys.get(s, 0) < 90]

    if still_missing and args.source in ("auto", "zenodo"):
        print(f"[Fallback] Fetching remaining systems via Zenodo: {still_missing}")
        download_via_zenodo(out, still_missing)

    final_counts = _count_verified_cases(out, args.systems)
    print(f"Verified {sum(final_counts.values())} total RE2 failure cases: {final_counts}")
    if any(final_counts[s] == 0 for s in args.systems):
        raise RuntimeError(f"Incomplete RE2 dataset download: {final_counts}")


if __name__ == "__main__":
    main()
