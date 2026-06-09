"""
models.py — ResNet-50, EfficientNet-B4 y ViT-B/16 con timm
"""

import timm
import torch.nn as nn


def build_model(model_name: str, num_classes: int = 7, pretrained: bool = True):
    """
    Construye uno de los 3 modelos del proyecto.

    Args:
        model_name: 'resnet50' | 'efficientnet_b4' | 'vit_base_patch16_224'
        num_classes: número de clases (7 para ISIC 2018)
        pretrained: usar pesos de ImageNet

    Returns:
        modelo listo para fine-tuning
    """
    model = timm.create_model(
        model_name,
        pretrained=pretrained,
        num_classes=num_classes,
    )
    return model


def freeze_backbone(model, model_name: str):
    """
    Congela el backbone — solo entrena el clasificador final.
    Útil para las primeras épocas (fase 1 del entrenamiento).
    """
    if "vit" in model_name:
        # Para ViT congelar todo excepto head
        for name, param in model.named_parameters():
            if "head" not in name:
                param.requires_grad = False
    else:
        # Para ResNet / EfficientNet congelar todo excepto classifier/fc
        for name, param in model.named_parameters():
            if "classifier" not in name and "fc" not in name:
                param.requires_grad = False


def unfreeze_all(model):
    """Descongela todos los parámetros para fine-tuning completo (fase 2)."""
    for param in model.parameters():
        param.requires_grad = True


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total params:     {total:,}")
    print(f"  Trainable params: {trainable:,}")


# ─── Modelos disponibles ──────────────────────────────────────────────────────
MODELS = {
    "resnet50":                 "resnet50",
    "efficientnet_b4":          "efficientnet_b4",
    "vit_base_patch16_224":     "vit_base_patch16_224",
}
