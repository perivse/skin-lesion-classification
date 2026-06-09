# 🔬 Skin Lesion Classification — ISIC 2018

Comparative study of three deep learning architectures for multi-class skin lesion classification using the ISIC 2018 Task 3 dataset.

**Models compared:** ResNet-50 · EfficientNet-B4 · ViT-B/16

---

## 📊 Results

| Model | Accuracy | Macro F1 |
|---|---|---|
| ResNet-50 | 84.90% | 0.7109 |
| EfficientNet-B4 | 88.09% | 0.7965 |
| **ViT-B/16** | **88.49%** | **0.8288** |

### Per-class F1-score

| Class | Condition | ResNet-50 | EfficientNet-B4 | ViT-B/16 |
|---|---|---|---|---|
| MEL | Melanoma | 0.60 | 0.65 | 0.70 |
| NV | Melanocytic nevus | 0.93 | 0.94 | 0.94 |
| BCC | Basal cell carcinoma | 0.78 | 0.85 | 0.85 |
| AKIEC | Actinic keratosis | 0.62 | 0.70 | 0.75 |
| BKL | Benign keratosis | 0.68 | 0.75 | 0.80 |
| DF | Dermatofibroma | 0.69 | 0.80 | 0.89 |
| VASC | Vascular lesion | 0.68 | 0.88 | 0.88 |

> **Primary metric: Macro F1** — used due to strong class imbalance (NV = 66.9% of samples).

---

## 🗂️ Project Structure

```
skin_cancer_project/
├── src/
│   ├── dataset.py        # ISIC 2018 loader, augmentation, class weights
│   ├── models.py         # ResNet-50, EfficientNet-B4, ViT-B/16 via timm
│   ├── train.py          # Two-phase training loop with fp16
│   └── evaluate.py       # Metrics, confusion matrices, comparison plots
├── results/              # Generated plots (not tracked)
├── models/               # Saved checkpoints (not tracked)
├── data/                 # Dataset files (not tracked)
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup

**Requirements:** Python 3.9+, CUDA-capable GPU (tested on RTX 4060 8GB)

```bash
pip install -r requirements.txt
```

---

## 📁 Dataset

Download **ISIC 2018 Task 3** from the official archive:
👉 https://challenge.isic-archive.com/data/#2018

Place files as follows:
```
data/raw/
├── ISIC2018_Task3_Training_Input/   # ~10k .jpg images
└── ISIC2018_Task3_Training_GroundTruth.csv
```

---

## 🚀 Usage

### Train

```bash
# Train each model individually
python src/train.py --model resnet50
python src/train.py --model efficientnet_b4
python src/train.py --model vit_base_patch16_224
```

Each run uses a **two-phase strategy**:
- Phase 1 (8 epochs): frozen backbone, only classifier head trained
- Phase 2 (30 epochs): full fine-tuning at lower learning rate

Best checkpoint saved automatically to `models/` based on validation Macro F1.

### Evaluate

```bash
# Single model
python src/evaluate.py --model resnet50

# Compare all trained models
python src/evaluate.py --compare_all
```

Generates in `results/`:
- Normalized confusion matrix per model
- Training curves (loss, accuracy, F1)
- Side-by-side bar chart comparison

---

## 🧠 Key Design Choices

| Choice | Detail |
|---|---|
| Loss function | Cross-entropy with balanced class weights + label smoothing (ε=0.1) |
| Input resolution | 224px for ResNet-50 and ViT-B/16 · 384px for EfficientNet-B4 |
| Mixed precision | fp16 via `torch.cuda.amp` |
| Pre-trained weights | ImageNet via `timm` library |
| Split | 70% train · 15% val · 15% test (stratified) |
| Optimizer | AdamW + Cosine Annealing LR |

---

## 💻 Hardware

Trained on **NVIDIA RTX 4060 (8GB VRAM)**

---

## 📄 Paper

A full IEEE-format paper with methodology, results, and analysis is included in [`paper_overleaf/main.tex`](paper_overleaf/main.tex) — ready to compile on [Overleaf](https://overleaf.com).

---

## 📚 References

- Tschandl et al. — [HAM10000 dataset](https://doi.org/10.1038/sdata.2018.161)
- He et al. — [Deep Residual Learning (ResNet)](https://arxiv.org/abs/1512.03385)
- Tan & Le — [EfficientNet](https://arxiv.org/abs/1905.11946)
- Dosovitskiy et al. — [Vision Transformer (ViT)](https://arxiv.org/abs/2010.11929)
- Wightman — [timm library](https://github.com/rwightman/pytorch-image-models)
