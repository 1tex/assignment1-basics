from __future__ import annotations

import argparse
import datetime as dt
import os
from pathlib import Path
from typing import Iterable


def _ts() -> str:
    return dt.datetime.now().strftime("%Y%m%d-%H%M%S")


def _iter_files(runs_dir: Path) -> Iterable[Path]:
    for p in runs_dir.iterdir():
        if p.is_file():
            yield p


def _category(name: str) -> str:
    # very small heuristic to keep things tidy
    if name.startswith("ts_longrun"):
        return "longrun"
    if name.startswith("ts_lr4_") or name.startswith("ts_lr3_") or name.startswith("ts_lr2_") or name.startswith("ts_lr_"):
        return "sweeps/lr"
    if name.startswith("batch_probe_"):
        return "probes/batch"
    if name.startswith("ts_smoke"):
        return "smoke"
    return "misc"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Organize runs/ outputs into subfolders (dry-run by default).")
    ap.add_argument("--runs_dir", type=str, default="runs")
    ap.add_argument("--out_dir", type=str, default="runs/_organized")
    ap.add_argument("--dry_run", action="store_true", help="Print actions without moving files (recommended first).")
    ap.add_argument("--move", action="store_true", help="Actually move files and create symlinks back into runs/.")
    args = ap.parse_args(argv)

    if args.move and args.dry_run:
        raise ValueError("Choose either --dry_run or --move, not both.")
    if not args.move and not args.dry_run:
        args.dry_run = True

    runs_dir = Path(args.runs_dir).resolve()
    out_root = Path(args.out_dir).resolve() / _ts()

    if not runs_dir.exists():
        raise FileNotFoundError(runs_dir)

    actions = []
    for p in _iter_files(runs_dir):
        # don't touch organized outputs
        if p.name.startswith("_organized"):
            continue
        rel_cat = _category(p.name)
        dest_dir = out_root / rel_cat
        dest = dest_dir / p.name

        # skip if already a symlink (keep user's manual links)
        if p.is_symlink():
            continue

        actions.append((p, dest))

    if args.dry_run:
        print(f"[dry-run] would organize {len(actions)} files:")
        for src, dst in actions:
            print(f"  mv {src} -> {dst}")
            print(f"  ln -s {dst} -> {src}")
        print("\nTip: re-run with --move to actually perform the operations.")
        return

    # move
    print(f"[move] organizing {len(actions)} files under {out_root}")
    for src, dst in actions:
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.replace(src, dst)  # atomic rename within filesystem
        os.symlink(dst, src)  # keep old path working
    print("[move] done.")


if __name__ == "__main__":
    main()



