#!/usr/bin/env python3
"""Materialize frozen deterministic Newton-RL dataset splits and Halo-ready JSONLs."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Sequence

from newton_rl.worlds.schema import PhysicalWorld
from newton_rl.worlds.splits import (
    DEFAULT_NOISE_STD_REL,
    DEFAULT_SPLIT_SIZES,
    export_halo_jsonl,
    generate_splits,
    save_dataset_jsonl,
)

HALO_EXPORT_SPLITS: tuple[str, ...] = (
    "train_pilot",
    "train",
    "val_id",
    "test_id",
    "test_structural",
)


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def summarize_worlds(worlds: Sequence[PhysicalWorld]) -> dict[str, object]:
    """Compute count and domain/difficulty/version breakdowns for a split."""
    domain_counts = dict(sorted(Counter(w.domain for w in worlds).items()))
    difficulty_counts = dict(sorted(Counter(w.difficulty for w in worlds).items()))
    version_counts = dict(sorted(Counter(w.version for w in worlds).items()))
    unique_templates = len({w.template_id for w in worlds})
    return {
        "count": len(worlds),
        "unique_templates": unique_templates,
        "domains": domain_counts,
        "difficulties": difficulty_counts,
        "versions": version_counts,
    }


def build_datasets(
    *,
    data_dir: Path,
    base_seed: int = 42,
    noise_std_rel: float = DEFAULT_NOISE_STD_REL,
) -> dict[str, object]:
    """Generate frozen splits, export Halo JSONLs, and write `splits/manifest.json`."""
    splits_dir = data_dir / "splits"
    halo_dir = data_dir / "halo"
    splits_dir.mkdir(parents=True, exist_ok=True)
    halo_dir.mkdir(parents=True, exist_ok=True)

    splits = generate_splits(base_seed=base_seed, noise_std_rel=noise_std_rel)

    split_manifest: dict[str, object] = {}
    for split_name, expected_count in DEFAULT_SPLIT_SIZES.items():
        worlds = splits[split_name]
        if len(worlds) != expected_count:
            raise RuntimeError(
                f"Split {split_name!r} count mismatch: got {len(worlds)}, expected {expected_count}"
            )
        out_path = splits_dir / f"{split_name}.jsonl"
        save_dataset_jsonl(worlds, out_path)
        summary = summarize_worlds(worlds)
        summary["path"] = str(out_path.relative_to(data_dir.parent)) if data_dir.parent in out_path.parents else str(out_path)
        summary["sha256"] = sha256_file(out_path)
        summary["bytes"] = out_path.stat().st_size
        split_manifest[split_name] = summary

    halo_manifest: dict[str, object] = {}
    for split_name in HALO_EXPORT_SPLITS:
        worlds = splits[split_name]
        halo_path = halo_dir / f"{split_name}_halo.jsonl"
        export_halo_jsonl(worlds, halo_path)
        halo_manifest[split_name] = {
            "count": len(worlds),
            "path": str(halo_path.relative_to(data_dir.parent)) if data_dir.parent in halo_path.parents else str(halo_path),
            "sha256": sha256_file(halo_path),
            "bytes": halo_path.stat().st_size,
        }

    manifest = {
        "base_seed": base_seed,
        "noise_std_rel": noise_std_rel,
        "total_worlds": sum(len(w) for w in splits.values()),
        "splits": split_manifest,
        "halo_exports": halo_manifest,
    }

    manifest_path = splits_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "data",
        help="Root data directory (default: <repo>/data)",
    )
    parser.add_argument("--base-seed", type=int, default=42)
    parser.add_argument("--noise-std-rel", type=float, default=DEFAULT_NOISE_STD_REL)
    args = parser.parse_args()

    manifest = build_datasets(
        data_dir=args.data_dir,
        base_seed=args.base_seed,
        noise_std_rel=args.noise_std_rel,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
