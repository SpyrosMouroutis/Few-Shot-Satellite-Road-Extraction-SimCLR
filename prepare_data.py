import argparse
import random
import shutil
from pathlib import Path

import numpy as np
from PIL import Image


def tile_image_only(img_path: Path, out_dir: Path, tile_size: int = 256) -> int:
    img = Image.open(img_path).convert("RGB")
    w, h = img.size
    count = 0
    for y in range(0, h - tile_size + 1, tile_size):
        for x in range(0, w - tile_size + 1, tile_size):
            tile = img.crop((x, y, x + tile_size, y + tile_size))
            tile.save(out_dir / f"{img_path.stem}_{y}_{x}.jpg", quality=95)
            count += 1
    return count


def tile_pair(
    img_path: Path,
    mask_path: Path,
    out_img_dir: Path,
    out_mask_dir: Path,
    tile_size: int = 256,
    min_mean: float = 2.0,
) -> int:
    img = Image.open(img_path).convert("RGB")
    mask = Image.open(mask_path).convert("L")
    w, h = img.size
    count = 0
    for y in range(0, h - tile_size + 1, tile_size):
        for x in range(0, w - tile_size + 1, tile_size):
            mask_tile = mask.crop((x, y, x + tile_size, y + tile_size))
            if min_mean > 0.0 and np.asarray(mask_tile, dtype=np.float32).mean() < min_mean:
                continue
            img_tile = img.crop((x, y, x + tile_size, y + tile_size))
            stem = f"{img_path.stem}_{y}_{x}"
            img_tile.save(out_img_dir / f"{stem}.jpg", quality=95)
            mask_tile.save(out_mask_dir / f"{stem}.png")
            count += 1
    return count


def reset_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare DeepGlobe 256x256 tiles with leak-free train/val/test splits.")
    parser.add_argument("--raw_dir", type=Path, default=Path("raw_deepglobe"))
    parser.add_argument("--out_dir", type=Path, default=Path("data"))
    parser.add_argument("--tile_size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train_min_mean", type=float, default=2.0)
    parser.add_argument("--skip_unlabeled", action="store_true", help="Skip re-tiling data/unlabeled/")
    parser.add_argument("--skip_train", action="store_true", help="Skip re-tiling data/train/")
    args = parser.parse_args()

    all_sats = sorted(args.raw_dir.rglob("*_sat.jpg"))
    labeled_pairs: list[tuple[Path, Path]] = []
    unlabeled_only: list[Path] = []

    for sat_path in all_sats:
        mask_path = sat_path.with_name(sat_path.name.replace("_sat.jpg", "_mask.png"))
        if mask_path.exists():
            labeled_pairs.append((sat_path, mask_path))
        else:
            unlabeled_only.append(sat_path)

    rng = random.Random(args.seed)
    rng.shuffle(labeled_pairs)

    n_total = len(labeled_pairs)
    n_train = int(0.85 * n_total)
    train_pairs = labeled_pairs[:n_train]
    heldout_pairs = labeled_pairs[n_train:]
    n_val = len(heldout_pairs) // 2
    val_pairs = heldout_pairs[:n_val]
    test_pairs = heldout_pairs[n_val:]

    print(
        f"Scenes found — Labeled: {n_total} (Train: {len(train_pairs)}, Val: {len(val_pairs)}, Test: {len(test_pairs)}) "
        f"| Unlabeled-only: {len(unlabeled_only)}",
        flush=True,
    )

    if not args.skip_unlabeled:
        unlabeled_dir = args.out_dir / "unlabeled"
        reset_dir(unlabeled_dir)
        # Strictly exclude val and test scenes from SSL pre-training
        ssl_scenes = [sat for sat, _ in train_pairs] + unlabeled_only
        n_unlabeled = sum(tile_image_only(p, unlabeled_dir, args.tile_size) for p in ssl_scenes)
        print(f"Saved {n_unlabeled} unlabeled tiles to {unlabeled_dir}", flush=True)

    if not args.skip_train:
        train_img = args.out_dir / "train" / "images"
        train_mask = args.out_dir / "train" / "masks"
        reset_dir(train_img)
        reset_dir(train_mask)
        n_tr = sum(
            tile_pair(s, m, train_img, train_mask, args.tile_size, min_mean=args.train_min_mean)
            for s, m in train_pairs
        )
        print(f"Saved {n_tr} train tiles (min_mean={args.train_min_mean}) to {args.out_dir / 'train'}", flush=True)

    for split_name, pairs in (("val", val_pairs), ("test", test_pairs)):
        img_dir = args.out_dir / split_name / "images"
        mask_dir = args.out_dir / split_name / "masks"
        reset_dir(img_dir)
        reset_dir(mask_dir)
        # min_mean=0.0 preserves all road-free tiles for unbiased evaluation
        n_tiles = sum(
            tile_pair(s, m, img_dir, mask_dir, args.tile_size, min_mean=0.0)
            for s, m in pairs
        )
        print(f"Saved {n_tiles} {split_name} tiles (unfiltered, min_mean=0.0) to {args.out_dir / split_name}", flush=True)


if __name__ == "__main__":
    main()