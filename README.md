# Few-Shot Satellite Road Segmentation with SimCLR & U-Net

Pixel-level road extraction from high-resolution RGB satellite imagery using **SimCLR self-supervised pre-training** followed by **few-shot U-Net fine-tuning** on the [DeepGlobe Road Extraction Dataset](http://deepglobe.org/).

Annotating road networks at pixel precision is slow and expensive, whereas raw satellite imagery is abundant. This repository evaluates how effectively contrastive pre-training on unlabeled aerial tiles improves downstream segmentation accuracy when only **1% (471 tiles)** or **5% (2,355 tiles)** of labeled masks are available, benchmarked against both **random initialization** and **supervised ImageNet-1K transfer learning** under a strict, leak-free `train / val / test` protocol across three random seeds (`42, 123, 999`).

---

## Project Overview & Organization

The pipeline is implemented in PyTorch with automatic mixed precision (`torch.amp`) for single-GPU execution (tested on an NVIDIA RTX 2070 SUPER 8 GB):

1. **Leak-Free Tile Preparation (`prepare_data.py`)**
   - Slices $1024 \times 1024$ DeepGlobe satellite scenes into $256 \times 256$ patches with strict scene-level splitting (`0` parent-scene overlap): **5,292** training scenes (85%), **467** validation scenes (7.5%), and **467** held-out test scenes (7.5%).
   - Builds an unlabeled pre-training pool of **122,176 tiles** (`7,636` scenes = `5,292` training scenes + `2,344` unlabeled DeepGlobe scenes), strictly excluding all `val` and `test` scenes.
   - Applies a foreground filter (`min_mean=2.0`, i.e., $\ge 0.8\%$ road pixels) **only** to training tiles (`47,104` tiles total; 1% = `471`, 5% = `2,355`) to mitigate extreme class imbalance during training.
   - Preserves **all** tiles (`min_mean=0.0`, unfiltered) for both validation (**7,472 tiles**) and held-out testing (**7,472 tiles**) so false positives on road-free terrain are fully penalized.
2. **Stage 1 — Self-Supervised Contrastive Pre-Training (`train_ssl.py`)**
   - Trains a **ResNet-18** encoder with a 2-layer MLP projection head ($512 \rightarrow 512 \rightarrow 128$) using **NT-Xent (SimCLR) loss** ($\tau = 0.2$) and multi-view satellite augmentations (random resized crops, flips, color jitter, grayscale, and Gaussian blur).
3. **Stage 2 — Few-Shot U-Net Fine-Tuning (`train_seg.py`, `model_unet.py`)**
   - Transfers the pre-trained ResNet-18 encoder into a **U-Net decoder** with skip connections (`conv1` through `layer4`) and fine-tunes end-to-end with an equally weighted **0.5 BCE + 0.5 Soft Dice loss** on 1% and 5% labeled splits across 3 seeds (`42, 123, 999`).
   - Supports frozen-encoder representation probing (`--freeze_encoder`) and differential encoder/decoder learning rates (`--encoder_lr`).
4. **Inference, TTA & Leak-Free Evaluation (`eval_tta.py`, `visualize.py`)**
   - `eval_tta.py` sweeps probability thresholds (`0.30`–`0.65`) strictly on `data/val/` to lock `best_t`, then evaluates **once** on the held-out `data/test/` (`7,472` unfiltered tiles) under both single-pass (`1x`) and full 8-symmetry dihedral ($D_4$) Test-Time Augmentation (`8x`), reporting fixed $t=0.50$ and validation-locked calibrated metrics alongside true-color comparison grids.

### Repository Structure

```text
.
├── dataset.py          # PyTorch Dataset classes for SimCLR pairs and deterministic segmentation splits
├── eval_tta.py         # Leak-free Val->Test evaluator with 1x / 4x / 8x D4 TTA and visual grid export
├── model_unet.py       # ResNet-18 U-Net architecture (supports SSL, ImageNet-1K, and encoder freezing)
├── prepare_data.py     # CLI script for scene-level train/val/test splitting and 256x256 tile extraction
├── README.md           # Project overview, results, references, and replication instructions
├── train_seg.py        # Stage 2 few-shot U-Net training & validation loop
├── train_ssl.py        # Stage 1 self-supervised SimCLR training loop (defines SimCLRModel & NT-Xent)
├── visualize.py        # Single-pass true-color satellite comparison grid generator
└── results/            # Comparison plots & experiment logs (binary .pt weights excluded via .gitignore)
    ├── 01_subset_10k_pretrain/   # 10k-tile (directory-order) SimCLR exploratory runs
    ├── 02_full_122k_pretrain/    # Initial 122,176-tile SimCLR runs
    ├── 03_full_122k_tta_eval/    # Initial TTA exploration outputs
    ├── 04_part1_extensions/      # Frozen-encoder probing & differential-LR ablation logs
    └── 05_clean_3seed/           # Final leak-free 3-seed (42, 123, 999) unfiltered Val->Test logs & plots
```

---

## Experimental Results

### 1. Main Held-Out Test Results (`7,472` Unfiltered Tiles, `467` Scenes, `mean ± std` over 3 Seeds)

All checkpoints are selected by best `Val IoU` on the `7,472` unfiltered validation tiles, and calibrated thresholds are locked strictly on `data/val/` before single-shot evaluation on `data/test/`.

| Labeled Split        | Initialization                   |  Eval Mode  |   Test IoU ($t=0.50$)    |   Test Dice ($t=0.50$)   | Test Cal. IoU (Val-Locked $t$) |      Test Cal. Dice      | $\Delta$ IoU vs. Scratch ($t=0.50$) |
| :------------------- | :------------------------------- | :---------: | :----------------------: | :----------------------: | :----------------------------: | :----------------------: | :---------------------------------: |
| **1% (471 tiles)**   | Random-Init U-Net                | Single-pass |   $20.48\% \pm 3.93\%$   |   $33.83\% \pm 5.29\%$   |      $20.48\% \pm 3.93\%$      |   $33.83\% \pm 5.29\%$   |                  —                  |
| **1% (471 tiles)**   | Random-Init + 8x $D_4$ TTA       |   8x TTA    |   $21.27\% \pm 4.41\%$   |   $34.86\% \pm 5.85\%$   |      $21.13\% \pm 4.59\%$      |   $34.66\% \pm 6.08\%$   |                  —                  |
| **1% (471 tiles)**   | **SimCLR (Full Pool, Ours)**     | Single-pass | **$37.06\% \pm 1.06\%$** | **$54.06\% \pm 1.13\%$** |    **$37.63\% \pm 0.70\%$**    | **$54.68\% \pm 0.74\%$** |            **+16.58 pp**            |
| **1% (471 tiles)**   | **SimCLR + 8x $D_4$ TTA (Ours)** |   8x TTA    | **$39.40\% \pm 0.43\%$** | **$56.53\% \pm 0.44\%$** |    **$39.44\% \pm 0.22\%$**    | **$56.56\% \pm 0.23\%$** |            **+18.13 pp**            |
| **1% (471 tiles)**   | ImageNet-1K (Sup. Ref.)          | Single-pass |   $41.89\% \pm 1.51\%$   |   $59.03\% \pm 1.49\%$   |      $43.23\% \pm 0.99\%$      |   $60.36\% \pm 0.94\%$   |              +21.41 pp              |
| **1% (471 tiles)**   | ImageNet-1K + 8x $D_4$ TTA       |   8x TTA    |   $44.99\% \pm 0.62\%$   |   $62.06\% \pm 0.59\%$   |      $45.27\% \pm 0.69\%$      |   $62.32\% \pm 0.66\%$   |              +23.72 pp              |
| **5% (2,355 tiles)** | Random-Init U-Net                | Single-pass |   $43.77\% \pm 0.24\%$   |   $60.89\% \pm 0.23\%$   |      $43.70\% \pm 0.26\%$      |   $60.82\% \pm 0.25\%$   |                  —                  |
| **5% (2,355 tiles)** | Random-Init + 8x $D_4$ TTA       |   8x TTA    |   $44.67\% \pm 0.29\%$   |   $61.75\% \pm 0.27\%$   |      $44.54\% \pm 0.28\%$      |   $61.63\% \pm 0.27\%$   |                  —                  |
| **5% (2,355 tiles)** | **SimCLR (Full Pool, Ours)**     | Single-pass | **$47.08\% \pm 0.34\%$** | **$64.02\% \pm 0.31\%$** |    **$47.01\% \pm 0.34\%$**    | **$63.96\% \pm 0.31\%$** |            **+3.31 pp**             |
| **5% (2,355 tiles)** | **SimCLR + 8x $D_4$ TTA (Ours)** |   8x TTA    | **$48.27\% \pm 0.32\%$** | **$65.11\% \pm 0.29\%$** |    **$48.28\% \pm 0.31\%$**    | **$65.11\% \pm 0.28\%$** |            **+3.60 pp**             |
| **5% (2,355 tiles)** | ImageNet-1K (Sup. Ref.)          | Single-pass |   $51.79\% \pm 0.08\%$   |   $68.24\% \pm 0.07\%$   |      $51.72\% \pm 0.08\%$      |   $68.18\% \pm 0.07\%$   |              +8.02 pp               |
| **5% (2,355 tiles)** | ImageNet-1K + 8x $D_4$ TTA       |   8x TTA    |   $53.55\% \pm 0.08\%$   |   $69.75\% \pm 0.07\%$   |      $53.55\% \pm 0.08\%$      |   $69.75\% \pm 0.07\%$   |              +8.88 pp               |

The ± std reflects fine-tuning seeds only (label subset, initialization, shuffling); SimCLR pre-training was run once.

### Key Findings

- **Large accuracy gain & variance reduction on 1% labels:** Training from scratch is highly unstable on 471 tiles (`20.48% ± 3.93%` single-pass IoU), frequently hallucinating false-positive roads on empty terrain. Full-pool SimCLR improves single-pass test IoU by **+16.58 pp** (`37.06% ± 1.06%`) and 8x $D_4$ TTA test IoU by **+18.13 pp** (`39.40% ± 0.43%`), cutting seed-to-seed standard deviation by about **10x** under TTA and recovering **77.4%** of the single-pass gap to 1.28M-label supervised ImageNet-1K (`41.89%`) using **zero pre-training labels**.
- **Consistent gains on 5% labels:** SimCLR improves held-out test IoU by **+3.31 pp** single-pass (`43.77% → 47.08%`) and **+3.60 pp** with 8x $D_4$ TTA (`44.67% → 48.27%`), with tight seed-to-seed variance (`±0.32%`).
- **Threshold calibration under disjoint splits:** Once `val` and `test` are strictly separated, val-locked calibration changes SimCLR 8x TTA results very little (`+0.04 pp` at 1%, `+0.01 pp` at 5%), though it helps some models (ImageNet 1% single-pass: `+1.34 pp`) and slightly hurts others.
- **Frozen-encoder probing (`results/04_part1_extensions/`):** Freezing the ResNet-18 encoder and training only the U-Net decoder on 1% labels (`seed=42`) confirms that SimCLR learns transferable semantic road features (`37.02%` vs. `16.05%` IoU for a frozen random backbone, with frozen ImageNet-1K at `41.10%`).
- **Scope & Future Work:** All experiments in this repository operate strictly on 3-channel RGB DeepGlobe imagery. Extending self-supervised pre-training to non-RGB remote sensing modalities (e.g., multispectral or SAR bands where supervised ImageNet weights do not apply) remains an important direction for future work.

---

## Qualitative Test-Set Comparison (8x $D_4$ TTA, `seed=42`)

![1% Labeled Split Held-Out Test Comparison](results/05_clean_3seed/comparison_test_8x_1pct.png)

![5% Labeled Split Held-Out Test Comparison](results/05_clean_3seed/comparison_test_8x_5pct.png)

---

## References & External Libraries

### Libraries & Frameworks

- **PyTorch & Torchvision** (`torch`, `torchvision`): Core deep learning framework, `torch.amp` mixed precision, and ResNet-18 backbone / ImageNet-1K weights ([pytorch.org](https://pytorch.org/)).
- **NumPy** (`numpy`): Numerical array operations and mask statistics ([numpy.org](https://numpy.org/)).
- **Pillow** (`PIL`): Satellite image and mask loading, cropping, and saving ([python-pillow.org](https://python-pillow.org/)).
- **Matplotlib** (`matplotlib`): Qualitative segmentation grid rendering ([matplotlib.org](https://matplotlib.org/)).

### Dataset & Foundational Papers

- **DeepGlobe Road Extraction Dataset:** I. Demir et al., _"DeepGlobe 2018: A Challenge to Parse the Earth through Satellite Images,"_ CVPR Workshops, 2018 ([deepglobe.org](http://deepglobe.org/)).
- **SimCLR:** T. Chen et al., _"A Simple Framework for Contrastive Learning of Visual Representations,"_ ICML, 2020 ([arXiv:2002.05709](https://arxiv.org/abs/2002.05709)).
- **U-Net:** O. Ronneberger, P. Fischer, and T. Brox, _"U-Net: Convolutional Networks for Biomedical Image Segmentation,"_ MICCAI, 2015 ([arXiv:1505.04597](https://arxiv.org/abs/1505.04597)).
- **ResNet:** K. He et al., _"Deep Residual Learning for Image Recognition,"_ CVPR, 2016 ([arXiv:1512.03385](https://arxiv.org/abs/1512.03385)).

All training loops, SimCLR NT-Xent loss, ResNet-18 U-Net decoder, dataset loaders, and $D_4$ TTA evaluation scripts in this repository are custom PyTorch implementations written from scratch on top of `torchvision.models.resnet18`.

---

## Installation & Dependencies

Python 3.10+ and a CUDA-capable GPU are recommended.

```bash
# 1. Create and activate a virtual environment
python -m venv .venv

# Windows PowerShell:
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1

# Linux / macOS:
# source .venv/bin/activate

# 2. Install PyTorch (adjust CUDA index URL for your system if needed)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 3. Install remaining dependencies
pip install numpy pillow matplotlib
```

---

## Running the Code

### 1. Data Preparation

Download the DeepGlobe Road Extraction dataset into `raw_deepglobe/` and generate the leak-free `256x256` tiles (`train` with `min_mean=2.0`, `val` and `test` unfiltered with `min_mean=0.0`):

```bash
python -u prepare_data.py --raw_dir raw_deepglobe --out_dir data --seed 42
```

_(If `data/unlabeled/` and `data/train/` are already prepared and you only want to rebuild `val` and `test`, pass `--skip_unlabeled --skip_train`.)_

### 2. Stage 1 — Self-Supervised SimCLR Pre-Training

Pre-train the ResNet-18 encoder across all `122,176` unlabeled tiles (`~4.5 hours` on an RTX 2070 SUPER):

```bash
python -u train_ssl.py --data_dir data/unlabeled --epochs 15 --batch_size 128 --max_samples 150000 --out results/02_full_122k_pretrain/encoder_ssl_full.pt
```

_(For a quick proof-of-concept run on the first 10,000 tiles in directory order, pass `--max_samples 10000 --epochs 10`.)_

### 3. Stage 2 — Few-Shot U-Net Fine-Tuning (3 Seeds)

Train Random-Init, Supervised ImageNet-1K, and SimCLR U-Net models on 1% (`471` tiles) and 5% (`2,355` tiles) labeled splits across seeds `42`, `123`, and `999`:

```bash
# Example for seed=42, 1% split (repeat for --seed 123, 999 and --fraction 0.05)
python -u train_seg.py --fraction 0.01 --seed 42 --epochs 15 --out results/05_clean_3seed/unet_rand_1pct_s42.pt
python -u train_seg.py --imagenet --fraction 0.01 --seed 42 --epochs 15 --out results/05_clean_3seed/unet_imagenet_1pct_s42.pt
python -u train_seg.py --ssl_weights results/02_full_122k_pretrain/encoder_ssl_full.pt --fraction 0.01 --seed 42 --epochs 15 --out results/05_clean_3seed/unet_ssl_1pct_s42.pt
```

_(Optional: add `--freeze_encoder` for decoder-only representation probing, or `--encoder_lr 1e-4 --lr 1e-3 --epochs 25` for differential learning rate fine-tuning.)_

### 4. Inference & Leak-Free Evaluation (`Val → Test`)

Evaluate trained checkpoints on the held-out `data/test/` set (`7,472` unfiltered tiles) using single-pass (`1x`) or full 8x dihedral ($D_4$) TTA (`8x`), with threshold calibration locked strictly on `data/val/`, and export side-by-side visual predictions:

```bash
# Single-pass (1x) held-out test evaluation
python -u eval_tta.py --tta_mode 1x \
    --rand_weights results/05_clean_3seed/unet_rand_1pct_s42.pt \
    --imagenet_weights results/05_clean_3seed/unet_imagenet_1pct_s42.pt \
    --ssl_weights results/05_clean_3seed/unet_ssl_1pct_s42.pt

# Full 8x D4 TTA held-out test evaluation + qualitative comparison grid
python -u eval_tta.py --tta_mode 8x \
    --rand_weights results/05_clean_3seed/unet_rand_1pct_s42.pt \
    --imagenet_weights results/05_clean_3seed/unet_imagenet_1pct_s42.pt \
    --ssl_weights results/05_clean_3seed/unet_ssl_1pct_s42.pt \
    --out results/05_clean_3seed/comparison_test_8x_1pct.png
```

---

## Author

**Spyridon Mouroutis** — Electrical & Computer Engineering, Technical University of Crete
