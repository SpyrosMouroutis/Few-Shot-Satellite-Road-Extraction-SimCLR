import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import SegmentationDataset
from model_unet import ResNet18UNet

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
THRESHOLDS = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65]


def predict_tta(model: torch.nn.Module, imgs: torch.Tensor, tta_mode: str) -> torch.Tensor:
    if tta_mode == "1x":
        return torch.sigmoid(model(imgs))

    if tta_mode == "4x":
        probs = torch.sigmoid(model(imgs))
        probs += torch.flip(torch.sigmoid(model(torch.flip(imgs, dims=[3]))), dims=[3])
        probs += torch.flip(torch.sigmoid(model(torch.flip(imgs, dims=[2]))), dims=[2])
        probs += torch.rot90(torch.sigmoid(model(torch.rot90(imgs, k=1, dims=[2, 3]))), k=-1, dims=[2, 3])
        return probs / 4.0

    # Full 8x D4 dihedral group (4 rotations x 2 reflections)
    probs = torch.zeros((imgs.size(0), 1, imgs.size(2), imgs.size(3)), device=imgs.device, dtype=torch.float32)
    for k in range(4):
        rot = torch.rot90(imgs, k=k, dims=[2, 3])
        p_rot = torch.sigmoid(model(rot))
        probs += torch.rot90(p_rot, k=-k, dims=[2, 3])

        rot_flip = torch.flip(rot, dims=[3])
        p_rf = torch.sigmoid(model(rot_flip))
        probs += torch.rot90(torch.flip(p_rf, dims=[3]), k=-k, dims=[2, 3])
    return probs / 8.0


@torch.no_grad()
def sweep_thresholds(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    tta_mode: str,
    thresholds: list[float],
) -> dict[float, tuple[float, float]]:
    model.eval()
    inter = {t: 0.0 for t in thresholds}
    union = {t: 0.0 for t in thresholds}
    pred_sum = {t: 0.0 for t in thresholds}
    targ_sum = {t: 0.0 for t in thresholds}

    for imgs, masks in loader:
        imgs = imgs.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            probs = predict_tta(model, imgs, tta_mode)

        for t in thresholds:
            preds = (probs > t).float()
            inter[t] += (preds * masks).sum().item()
            union[t] += ((preds + masks) > 0).float().sum().item()
            pred_sum[t] += preds.sum().item()
            targ_sum[t] += masks.sum().item()

    results = {}
    for t in thresholds:
        iou = (inter[t] + 1e-6) / (union[t] + 1e-6)
        dice = (2.0 * inter[t] + 1e-6) / (pred_sum[t] + targ_sum[t] + 1e-6)
        results[t] = (iou, dice)
    return results


def load_model(weights_path: str, device: torch.device) -> ResNet18UNet:
    model = ResNet18UNet().to(device)
    state = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def unnormalize(img_tensor: torch.Tensor) -> np.ndarray:
    img = img_tensor.cpu().numpy().transpose(1, 2, 0)
    img = img * IMAGENET_STD + IMAGENET_MEAN
    return np.clip(img, 0.0, 1.0)


@torch.no_grad()
def save_comparison_grid(
    models: list[tuple[str, ResNet18UNet, float]],
    test_ds: SegmentationDataset,
    device: torch.device,
    tta_mode: str,
    out_path: Path,
    num_samples: int = 4,
) -> None:
    chosen, scenes = [], set()
    for idx in range(len(test_ds)):
        scene = Path(test_ds.imgs[idx]).name.split("_")[0]
        if scene in scenes:
            continue
        img, mask = test_ds[idx]
        if mask.mean().item() > 0.04:
            chosen.append((img, mask))
            scenes.add(scene)
        if len(chosen) == num_samples:
            break

    n_cols = 2 + len(models)
    fig, axes = plt.subplots(num_samples, n_cols, figsize=(3.2 * n_cols, 3.2 * num_samples))
    if num_samples == 1:
        axes = np.expand_dims(axes, axis=0)

    col_titles = ["Satellite Tile", "Ground Truth Mask"] + [f"{name} + {tta_mode} (t={t:.2f})" for name, _, t in models]
    for c, title in enumerate(col_titles):
        axes[0, c].set_title(title, fontsize=12, fontweight="bold")

    for r, (img, mask) in enumerate(chosen):
        axes[r, 0].imshow(unnormalize(img))
        axes[r, 1].imshow(mask.squeeze(0).numpy(), cmap="gray")
        inp = img.unsqueeze(0).to(device)

        for c, (_, model, thr) in enumerate(models, start=2):
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                prob = predict_tta(model, inp, tta_mode)
            pred = (prob > thr).float().squeeze().cpu().numpy()
            axes[r, c].imshow(pred, cmap="gray")

        for c in range(n_cols):
            axes[r, c].axis("off")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved test comparison grid to {out_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Leak-free Val->Test evaluation with 1x/4x/8x D4 TTA.")
    parser.add_argument("--val_img", type=str, default="data/val/images")
    parser.add_argument("--val_mask", type=str, default="data/val/masks")
    parser.add_argument("--test_img", type=str, default="data/test/images")
    parser.add_argument("--test_mask", type=str, default="data/test/masks")
    parser.add_argument("--tta_mode", type=str, choices=["1x", "4x", "8x"], default="8x")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--rand_weights", type=str, required=True)
    parser.add_argument("--imagenet_weights", type=str, default=None)
    parser.add_argument("--ssl_weights", type=str, required=True)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val_ds = SegmentationDataset(args.val_img, args.val_mask, fraction=1.0, augment=False)
    test_ds = SegmentationDataset(args.test_img, args.test_mask, fraction=1.0, augment=False)

    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    specs = [("Random-Init", args.rand_weights)]
    if args.imagenet_weights:
        specs.append(("ImageNet", args.imagenet_weights))
    specs.append(("SimCLR", args.ssl_weights))

    loaded_for_plot = []
    for name, w_path in specs:
        model = load_model(w_path, device)
        val_metrics = sweep_thresholds(model, val_loader, device, args.tta_mode, THRESHOLDS)
        best_t = max(val_metrics, key=lambda t: val_metrics[t][0])

        eval_ts = sorted({0.50, best_t})
        test_metrics = sweep_thresholds(model, test_loader, device, args.tta_mode, eval_ts)
        t50_iou, t50_dice = test_metrics[0.50]
        cal_iou, cal_dice = test_metrics[best_t]

        print(
            f"[{name:<11} | {args.tta_mode}] "
            f"Test t=0.50 IoU: {t50_iou * 100:.2f}% (Dice: {t50_dice * 100:.2f}%) | "
            f"Test Cal (val t={best_t:.2f}) IoU: {cal_iou * 100:.2f}% (Dice: {cal_dice * 100:.2f}%)",
            flush=True,
        )
        loaded_for_plot.append((name, model, best_t))

    if args.out is not None:
        save_comparison_grid(loaded_for_plot, test_ds, device, args.tta_mode, args.out)


if __name__ == "__main__":
    main()