# 🔬 Skin Lesion Classification — ISIC 2018
### ResNet-50 vs EfficientNet-B4 vs ViT-B/16

---

## Estructura del proyecto

```
skin_cancer_project/
├── data/
│   └── raw/                         ← aquí van los archivos del dataset
│       ├── ISIC2018_Task3_Training_Input/    ← carpeta con las imágenes .jpg
│       └── ISIC2018_Task3_Training_GroundTruth.csv
├── models/                          ← checkpoints (.pth) se guardan aquí
├── results/                         ← gráficas y métricas
├── src/
│   ├── dataset.py
│   ├── models.py
│   ├── train.py
│   └── evaluate.py
└── requirements.txt
```

---

## Paso 1 — Descarga el dataset

Ve a: https://challenge.isic-archive.com/data/#2018

Descarga (Task 3):
- **Training Data** → descomprime dentro de `data/raw/` (quedará como `data/raw/ISIC2018_Task3_Training_Input/`)
- **Training Ground Truth** → coloca el CSV en `data/raw/`

---

## Paso 2 — Instala dependencias

```bash
pip install -r requirements.txt
```

> Requiere Python 3.9+ y CUDA instalado (para RTX 4060).

---

## Paso 3 — Entrena los modelos

Corre cada modelo por separado (o déjalos corriendo de noche):

```bash
cd skin_cancer_project

# Modelo 1 — ResNet-50 (~1-1.5 hrs)
python src/train.py --model resnet50

# Modelo 2 — EfficientNet-B4 (~1.5-2 hrs)
python src/train.py --model efficientnet_b4

# Modelo 3 — ViT-B/16 (~2-2.5 hrs)
python src/train.py --model vit_base_patch16_224
```

Cada modelo:
- Fase 1 (5 épocas): entrena solo el clasificador final
- Fase 2 (15 épocas): fine-tuning completo con lr más bajo
- Guarda el mejor checkpoint automáticamente en `models/`
- Usa fp16 (mixed precision) → más rápido, menos VRAM

---

## Paso 4 — Evalúa y compara

```bash
# Evaluar un modelo individual
python src/evaluate.py --model resnet50

# Comparar los 3 modelos (después de entrenar todos)
python src/evaluate.py --compare_all
```

Genera automáticamente en `results/`:
- Matriz de confusión por modelo
- Curvas de entrenamiento (loss, accuracy, F1)
- Gráfica comparativa final

---

## Métricas que se reportan

| Métrica | Por qué importa |
|---|---|
| Accuracy | Métrica general |
| Macro F1 | **La más importante** — penaliza clases minoritarias |
| Precision / Recall | Por clase, en el classification report |

---

## Clases del dataset (ISIC 2018)

| Código | Enfermedad |
|---|---|
| MEL | Melanoma |
| NV | Melanocytic nevus |
| BCC | Basal cell carcinoma |
| AKIEC | Actinic keratosis |
| BKL | Benign keratosis |
| DF | Dermatofibroma |
| VASC | Vascular lesion |

---

## Tips para tu RTX 4060

- Si te quedas sin VRAM reduce batch size: `--batch_size 16`
- El ViT es el más pesado (~6-7 GB VRAM), úsalo al último
- Deja el ViT corriendo overnight tranquilamente
