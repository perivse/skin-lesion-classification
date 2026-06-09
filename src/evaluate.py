"""
evaluate.py — Evaluación final: métricas por clase, matriz de confusión, comparación de modelos

Uso:
    # Evaluar un modelo específico
    python src/evaluate.py --model resnet50

    # Comparar todos los modelos entrenados
    python src/evaluate.py --compare_all
"""

import os
import json
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, f1_score, roc_auc_score)
from tqdm import tqdm

from dataset import get_dataloaders, CLASS_NAMES, NUM_CLASSES
from models import build_model, MODELS
from train import DEFAULT_CONFIG


# ─── Evaluación en test set ───────────────────────────────────────────────────
@torch.no_grad()
def evaluate_model(model_name, config):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    safe_name = model_name.replace("/", "_")
    checkpoint = f"{config['models_dir']}/{safe_name}_best.pth"

    # ─── AJUSTE INTELIGENTE DE RESOLUCIÓN POR MODELO ───
    if "efficientnet_b4" in model_name:
        current_img_size = 384
        print(f"\n[INFO] Evaluando {model_name} a 384px...")
    else:
        current_img_size = 224
        print(f"\n[INFO] Evaluando {model_name} a 224px...")

    _, _, test_loader, _ = get_dataloaders(
        csv_path=config["csv_path"],
        img_dir=config["img_dir"],
        batch_size=config["batch_size"],
        img_size=current_img_size,  # <-- Variable dinámica aplicada
        num_workers=config["num_workers"],
    )

    model = build_model(model_name, num_classes=NUM_CLASSES, pretrained=False)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model = model.to(device)
    model.eval()

    all_preds, all_labels, all_probs = [], [], []
    for imgs, labels in tqdm(test_loader, desc="  test"):
        imgs = imgs.to(device)
        
        # Nueva sintaxis no obsoleta de PyTorch
        with torch.amp.autocast('cuda'):
            outputs = model(imgs)
            
        probs = torch.softmax(outputs, dim=1).cpu().numpy()
        preds = outputs.argmax(dim=1).cpu().numpy()
        all_probs.extend(probs)
        all_preds.extend(preds)
        all_labels.extend(labels.numpy())

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs  = np.array(all_probs)

    acc = accuracy_score(all_labels, all_preds)
    f1  = f1_score(all_labels, all_preds, average="macro", zero_division=0)

    print(f"\n{'─'*50}")
    print(f"Modelo: {model_name}")
    print(f"Accuracy: {acc:.4f}  |  Macro F1: {f1:.4f}")
    print(f"{'─'*50}")
    print(classification_report(all_labels, all_preds,
                                 target_names=CLASS_NAMES, zero_division=0))

    # Guardar matriz de confusión
    _plot_confusion_matrix(all_labels, all_preds, safe_name, config["results_dir"])

    # Guardar historial de entrenamiento
    history_path = f"{config['results_dir']}/{safe_name}_history.json"
    if os.path.exists(history_path):
        with open(history_path) as f:
            history = json.load(f)
        _plot_training_history(history, safe_name, config["results_dir"])

    return {"model": model_name, "accuracy": acc, "macro_f1": f1}


# ─── Gráfica de matriz de confusión ──────────────────────────────────────────
def _plot_confusion_matrix(labels, preds, safe_name, results_dir):
    cm = confusion_matrix(labels, preds)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Real")
    ax.set_title(f"Matriz de Confusión — {safe_name}")
    plt.tight_layout()
    path = f"{results_dir}/{safe_name}_confusion_matrix.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  → Guardada: {path}")


# ─── Gráfica de curvas de entrenamiento ──────────────────────────────────────
def _plot_training_history(history, safe_name, results_dir):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    epochs = range(1, len(history["train_loss"]) + 1)

    for ax, (tr_key, vl_key), title in zip(
        axes,
        [("train_loss","val_loss"), ("train_acc","val_acc"), ("train_f1","val_f1")],
        ["Loss", "Accuracy", "Macro F1"]
    ):
        ax.plot(epochs, history[tr_key], label="Train")
        ax.plot(epochs, history[vl_key], label="Val")
        ax.set_title(f"{title} — {safe_name}")
        ax.set_xlabel("Época")
        ax.legend()

    plt.tight_layout()
    path = f"{results_dir}/{safe_name}_training_curves.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  → Guardada: {path}")


# ─── Comparación de todos los modelos ────────────────────────────────────────
def compare_all_models(config):
    results = []
    for model_name in MODELS.keys():
        safe_name = model_name.replace("/", "_")
        checkpoint = f"{config['models_dir']}/{safe_name}_best.pth"
        if not os.path.exists(checkpoint):
            print(f"\n  ⚠ Checkpoint no encontrado para {model_name}, saltando...")
            continue
        res = evaluate_model(model_name, config)
        results.append(res)

    if not results:
        print("No hay modelos entrenados todavía.")
        return

    # Tabla comparativa
    print(f"\n{'='*50}")
    print("  COMPARACIÓN FINAL")
    print(f"{'='*50}")
    print(f"{'Modelo':<30} {'Accuracy':>10} {'Macro F1':>10}")
    print(f"{'─'*50}")
    for r in sorted(results, key=lambda x: x["macro_f1"], reverse=True):
        print(f"  {r['model']:<28} {r['accuracy']:>10.4f} {r['macro_f1']:>10.4f}")
    print(f"{'='*50}")

    # Gráfica comparativa
    names  = [r["model"].split("_")[0] for r in results]
    accs   = [r["accuracy"] for r in results]
    f1s    = [r["macro_f1"] for r in results]

    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - 0.2, accs, width=0.35, label="Accuracy", color="#4C8BE2")
    ax.bar(x + 0.2, f1s,  width=0.35, label="Macro F1", color="#E27C4C")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1.05)
    ax.set_title("Comparación de Modelos — ISIC 2018")
    ax.legend()
    plt.tight_layout()
    path = f"{config['results_dir']}/model_comparison.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"\n  → Gráfica comparativa guardada: {path}")


# ─── Entry point ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, choices=list(MODELS.keys()),
                        help="Evaluar un modelo específico")
    parser.add_argument("--compare_all", action="store_true",
                        help="Comparar todos los modelos entrenados")
    parser.add_argument("--img_dir",  type=str, default=DEFAULT_CONFIG["img_dir"])
    parser.add_argument("--csv_path", type=str, default=DEFAULT_CONFIG["csv_path"])
    args = parser.parse_args()

    config = DEFAULT_CONFIG.copy()
    config["img_dir"]  = args.img_dir
    config["csv_path"] = args.csv_path

    if args.compare_all:
        compare_all_models(config)
    elif args.model:
        evaluate_model(args.model, config)
    else:
        print("Usa --model <nombre> o --compare_all")