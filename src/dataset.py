"""
dataset.py — ISIC 2018 dataset loader con augmentation y class weights
"""

import os
import pandas as pd
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

import torch
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2

# ─── Clases ISIC 2018 ────────────────────────────────────────────────────────
CLASS_NAMES = [
    "MEL",   # Melanoma
    "NV",    # Melanocytic nevus
    "BCC",   # Basal cell carcinoma
    "AKIEC", # Actinic keratosis
    "BKL",   # Benign keratosis
    "DF",    # Dermatofibroma
    "VASC",  # Vascular lesion
]
NUM_CLASSES = len(CLASS_NAMES)

# ─── Transforms ──────────────────────────────────────────────────────────────
def get_transforms(split="train", img_size=224):
    if split == "train":
        return A.Compose([
            A.Resize(img_size, img_size),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, rotate_limit=30, p=0.5),
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.4),
            A.GaussNoise(p=0.2),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ])
    else:
        return A.Compose([
            A.Resize(img_size, img_size),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ])


# ─── Dataset ─────────────────────────────────────────────────────────────────
class ISIC2018Dataset(Dataset):
    def __init__(self, df, img_dir, transform=None):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.img_dir, row["image_id"] + ".jpg")
        image = np.array(Image.open(img_path).convert("RGB"))
        label = int(row["label"])

        if self.transform:
            image = self.transform(image=image)["image"]

        return image, label


# ─── Preparar splits ─────────────────────────────────────────────────────────
def prepare_dataframes(csv_path, val_size=0.15, test_size=0.15, seed=42):
    df = pd.read_csv(csv_path)

    # Convertir one-hot → label entero
    df["label"] = df[CLASS_NAMES].values.argmax(axis=1)
    df = df.rename(columns={"image": "image_id"})

    # Split estratificado
    train_df, temp_df = train_test_split(
        df, test_size=(val_size + test_size), stratify=df["label"], random_state=seed
    )
    relative_test = test_size / (val_size + test_size)
    val_df, test_df = train_test_split(
        temp_df, test_size=relative_test, stratify=temp_df["label"], random_state=seed
    )

    print(f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")
    print(f"Distribución train:\n{train_df['label'].value_counts().sort_index()}")

    return train_df, val_df, test_df


def get_class_weights(train_df):
    """Calcula pesos para combatir el imbalance de clases."""
    labels = train_df["label"].values
    weights = compute_class_weight("balanced", classes=np.unique(labels), y=labels)
    return torch.tensor(weights, dtype=torch.float32)


# ─── DataLoaders ─────────────────────────────────────────────────────────────
def get_dataloaders(csv_path, img_dir, batch_size=32, img_size=224, num_workers=4):
    train_df, val_df, test_df = prepare_dataframes(csv_path)

    train_ds = ISIC2018Dataset(train_df, img_dir, transform=get_transforms("train", img_size))
    val_ds   = ISIC2018Dataset(val_df,   img_dir, transform=get_transforms("val",   img_size))
    test_ds  = ISIC2018Dataset(test_df,  img_dir, transform=get_transforms("test",  img_size))

    # Shuffle=True clásico y confiable
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=True)

    class_weights = get_class_weights(train_df)

    return train_loader, val_loader, test_loader, class_weights