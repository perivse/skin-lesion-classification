"""
train.py — Entrenamiento de alto rendimiento con fp16, resolución inteligente y Label Smoothing
"""

import os
import argparse
import time
import json
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
from sklearn.metrics import f1_score, accuracy_score

from dataset import get_dataloaders, CLASS_NAMES, NUM_CLASSES
from models import build_model, freeze_backbone, unfreeze_all, count_params, MODELS

# ─── Config por defecto ───────────────────────────────────────────────────────
DEFAULT_CONFIG = {
    "img_dir":      "data/raw/ISIC2018_Task3_Training_Input",
    "csv_path":     "data/raw/ISIC2018_Task3_Training_GroundTruth.csv",
    "batch_size":   32,
    "num_workers":  4,
    # Fase 1: solo clasificador (backbone congelado)
    "epochs_phase1": 8,
    "lr_phase1":     1e-3,
    # Fase 2: fine-tuning completo
    "epochs_phase2": 30,
    "lr_phase2":     1e-4,
    "weight_decay":  1e-4,
    "models_dir":   "models",
    "results_dir":  "results",
}


# ─── Un epoch de entrenamiento ────────────────────────────────────────────────
def train_epoch(model, loader, optimizer, criterion, scaler, device):
    model.train()
    running_loss = 0.0
    all_preds, all_labels = [], []

    for imgs, labels in tqdm(loader, leave=False, desc="  train"):
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()

        # Nueva sintaxis no obsoleta de PyTorch para Mixed Precision (fp16)
        with torch.amp.autocast('cuda'):
            outputs = model(imgs)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * imgs.size(0)
        preds = outputs.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())

    epoch_loss = running_loss / len(loader.dataset)
    epoch_acc  = accuracy_score(all_labels, all_preds)
    epoch_f1   = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    return epoch_loss, epoch_acc, epoch_f1


# ─── Un epoch de validación ───────────────────────────────────────────────────
@torch.no_grad()
def val_epoch(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds, all_labels = [], []

    for imgs, labels in tqdm(loader, leave=False, desc="  val  "):
        imgs, labels = imgs.to(device), labels.to(device)
        with torch.amp.autocast('cuda'):
            outputs = model(imgs)
            loss = criterion(outputs, labels)

        running_loss += loss.item() * imgs.size(0)
        preds = outputs.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())

    epoch_loss = running_loss / len(loader.dataset)
    epoch_acc  = accuracy_score(all_labels, all_preds)
    epoch_f1   = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    return epoch_loss, epoch_acc, epoch_f1


# ─── Loop principal ───────────────────────────────────────────────────────────
def train_model(model_name, config):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"  Modelo : {model_name}")
    print(f"  Device : {device}")
    print(f"{'='*60}")

    # ─── AJUSTE INTELIGENTE DE RESOLUCIÓN POR MODELO ───
    if "efficientnet_b4" in model_name:
        current_img_size = 384
        print("[POWER-INFO] ¡Metiendo power! Resolución a 384px optimizada para EfficientNet-B4.")
    else:
        current_img_size = 224
        print(f"[POWER-INFO] Resolución nativa a 224px ideal para {model_name}.")

    # DataLoaders
    train_loader, val_loader, _, class_weights = get_dataloaders(
        csv_path=config["csv_path"],
        img_dir=config["img_dir"],
        batch_size=config["batch_size"],
        img_size=current_img_size,
        num_workers=config["num_workers"],
    )

    # Modelo
    model = build_model(model_name, num_classes=NUM_CLASSES, pretrained=True)
    model = model.to(device)
    print("\nParámetros del modelo:")
    count_params(model)

    # Loss robusta: Pesos por desbalance + Label Smoothing para máxima generalización
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    
    # Nueva sintaxis no obsoleta de PyTorch para el Scaler
    scaler = torch.amp.GradScaler('cuda')

    os.makedirs(config["models_dir"], exist_ok=True)
    os.makedirs(config["results_dir"], exist_ok=True)
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [],
               "train_f1": [], "val_f1": []}
    best_val_f1 = 0.0
    safe_name = model_name.replace("/", "_")

    # ── FASE 1: Solo clasificador ─────────────────────────────────────────────
    print(f"\n--- FASE 1: Backbone congelado ({config['epochs_phase1']} épocas) ---")
    freeze_backbone(model, model_name)
    optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                      lr=config["lr_phase1"], weight_decay=config["weight_decay"])
    scheduler = CosineAnnealingLR(optimizer, T_max=config["epochs_phase1"])

    for epoch in range(1, config["epochs_phase1"] + 1):
        t0 = time.time()
        tr_loss, tr_acc, tr_f1 = train_epoch(model, train_loader, optimizer, criterion, scaler, device)
        vl_loss, vl_acc, vl_f1 = val_epoch(model, val_loader, criterion, device)
        scheduler.step()
        elapsed = time.time() - t0
        print(f"  Época {epoch:02d} | "
              f"loss {tr_loss:.4f}/{vl_loss:.4f} | "
              f"acc {tr_acc:.3f}/{vl_acc:.3f} | "
              f"F1 {tr_f1:.3f}/{vl_f1:.3f} | "
              f"{elapsed/60:.1f} min")

        for k, v in zip(history.keys(), [tr_loss, vl_loss, tr_acc, vl_acc, tr_f1, vl_f1]):
            history[k].append(v)

        if vl_f1 > best_val_f1:
            best_val_f1 = vl_f1
            torch.save(model.state_dict(), f"{config['models_dir']}/{safe_name}_best.pth")
            print(f"  ✓ Checkpoint guardado (val F1={best_val_f1:.4f})")

    # ── FASE 2: Fine-tuning completo ──────────────────────────────────────────
    print(f"\n--- FASE 2: Fine-tuning completo ({config['epochs_phase2']} épocas) ---")
    unfreeze_all(model)
    optimizer = AdamW(model.parameters(), lr=config["lr_phase2"],
                      weight_decay=config["weight_decay"])
    scheduler = CosineAnnealingLR(optimizer, T_max=config["epochs_phase2"])

    for epoch in range(1, config["epochs_phase2"] + 1):
        t0 = time.time()
        tr_loss, tr_acc, tr_f1 = train_epoch(model, train_loader, optimizer, criterion, scaler, device)
        vl_loss, vl_acc, vl_f1 = val_epoch(model, val_loader, criterion, device)
        scheduler.step()
        elapsed = time.time() - t0
        print(f"  Época {epoch:02d} | "
              f"loss {tr_loss:.4f}/{vl_loss:.4f} | "
              f"acc {tr_acc:.3f}/{vl_acc:.3f} | "
              f"F1 {tr_f1:.3f}/{vl_f1:.3f} | "
              f"{elapsed/60:.1f} min")

        for k, v in zip(history.keys(), [tr_loss, vl_loss, tr_acc, vl_acc, tr_f1, vl_f1]):
            history[k].append(v)

        if vl_f1 > best_val_f1:
            best_val_f1 = vl_f1
            torch.save(model.state_dict(), f"{config['models_dir']}/{safe_name}_best.pth")
            print(f"  ✓ Checkpoint guardado (val F1={best_val_f1:.4f})")

    # Guardar historial
    with open(f"{config['results_dir']}/{safe_name}_history.json", "w") as f:
        json.dump(history, f, indent=2)

    print(f"\n✅ {model_name} terminado. Mejor val F1: {best_val_f1:.4f}")
    return history


# ─── Entry point ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True,
                        choices=list(MODELS.keys()),
                        help="Modelo a entrenar")
    parser.add_argument("--img_dir", type=str, default=DEFAULT_CONFIG["img_dir"])
    parser.add_argument("--csv_path", type=str, default=DEFAULT_CONFIG["csv_path"])
    parser.add_argument("--batch_size", type=int, default=DEFAULT_CONFIG["batch_size"])
    args = parser.parse_args()

    config = DEFAULT_CONFIG.copy()
    config["img_dir"] = args.img_dir
    config["csv_path"] = args.csv_path
    config["batch_size"] = args.batch_size

    train_model(args.model, config)