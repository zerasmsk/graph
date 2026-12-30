#!/usr/bin/env python3
"""Build 30-case blind annotation pilot, serve dual-assessor Web UI, or compute Cohen's kappa."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from easrca.annotation.pilot import (
    build_blind_annotation_pilot,
    compute_inter_annotator_agreement,
    export_adjudicated_sufficiency_annotations,
)
from easrca.annotation.web_app import serve_pilot_annotation_ui
from easrca.data.loader import discover_and_load_re2_cases


def main() -> None:
    parser = argparse.ArgumentParser(description="Dual-assessor blind pilot annotation workflow.")
    parser.add_argument("--data-root", type=str, default="data/rcaeval_re2")
    parser.add_argument("--pilot-dir", type=str, default="outputs/annotation_pilot")
    parser.add_argument("--pilot-size", type=int, default=30)
    parser.add_argument(
        "--systems",
        nargs="+",
        default=["re2-ob", "re2-ss"],
        help="Systems to include in the blind annotation set (default: source systems only).",
    )
    parser.add_argument("--build", action="store_true", help="Export 30-case blind pilot JSONs.")
    parser.add_argument("--serve", action="store_true", help="Start browser annotation UI.")
    parser.add_argument("--evaluate-agreement", action="store_true", help="Compute Cohen's kappa & Gwet's AC1.")
    parser.add_argument(
        "--export-adjudicated-labels",
        action="store_true",
        help="Export complete view_id -> adjudicated label mapping for the experiment pipeline.",
    )
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    pdir = Path(args.pilot_dir)

    if args.build:
        source_cases = discover_and_load_re2_cases(
            args.data_root, systems=args.systems
        )
        build_blind_annotation_pilot(source_cases, pdir, pilot_size=args.pilot_size)
        print(f"Exported blind pilot ({args.pilot_size} cases x 3 views) to {pdir}")

    if args.evaluate_agreement:
        r1_path = pdir / "assessor_1_ratings.json"
        r2_path = pdir / "assessor_2_ratings.json"
        r1 = {k: v["label"] for k, v in json.loads(r1_path.read_text(encoding="utf-8")).items()}
        r2 = {k: v["label"] for k, v in json.loads(r2_path.read_text(encoding="utf-8")).items()}
        stats = compute_inter_annotator_agreement(r1, r2)
        out_path = pdir / "agreement_report.json"
        out_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
        print(
            f"Agreement over {stats['num_items']} items: "
            f"Cohen's kappa = {stats['cohens_kappa']:.4f}, "
            f"Gwet's AC1 = {stats['gwets_ac1']:.4f}, "
            f"Disagreements = {stats['num_disagreements']}"
        )

    if args.export_adjudicated_labels:
        out_path = export_adjudicated_sufficiency_annotations(pdir)
        print(f"Exported adjudicated view-level labels to {out_path}")

    if args.serve:
        serve_pilot_annotation_ui(pdir, port=args.port)


if __name__ == "__main__":
    main()
