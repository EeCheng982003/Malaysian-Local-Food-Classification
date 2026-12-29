"""Shared deep learning model architectures for Malaysian Local Food Classification.

Implements 4 models across 3 distinct architecture families (9 Malaysian local food classes):
  1. MLPBaseline   - Feedforward Neural Network (64x64 flattened input -> 512 -> 256 -> 9)
  2. CustomCNN     - 5-block Conv+BN+ReLU+MaxPool + Global Average Pooling (ablation from scratch)
  3. ResNet-50     - Pretrained CNN (ImageNet-1K, layer4 + custom classification head)
  4. ViT-Small     - Pretrained Vision Transformer (timm vit_small_patch16_224, last 4 blocks + norm + head)
"""

from __future__ import annotations

import timm
import torch.nn as nn
import torchvision.models as models

NUM_CLASSES = 9
IMG_SIZE = 224
MLP_IMG_SIZE = 64

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
VIT_MEAN = (0.5, 0.5, 0.5)
VIT_STD = (0.5, 0.5, 0.5)

CLASSES = [
    "fried_noodles",
    "fried_rice",
    "kaya_toast",
    "laksa",
    "mixed_rice",
    "nasi_lemak",
    "popiah",
    "roti_canai",
    "satay",
]


class MLPBaseline(nn.Module):
    """Pure flattened-image MLP baseline (ignores spatial inductive bias)."""

    def __init__(self, num_classes: int = NUM_CLASSES, img_size: int = MLP_IMG_SIZE):
        super().__init__()
        in_dim = 3 * img_size * img_size
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class CustomCNN(nn.Module):
    """5-block Custom CNN from scratch (adapted from midsem model to 9 classes)."""

    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        self.block4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        self.block5 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = self.gap(x)
        return self.classifier(x)


def build_resnet50(num_classes: int = NUM_CLASSES, pretrained: bool = False) -> nn.Module:
    """ImageNet-1K ResNet-50 with layer4 and custom FC head trainable."""
    weights = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet50(weights=weights)
    for p in model.parameters():
        p.requires_grad = False
    for p in model.layer4.parameters():
        p.requires_grad = True
    model.fc = nn.Sequential(
        nn.Linear(model.fc.in_features, 256),
        nn.ReLU(inplace=True),
        nn.Dropout(0.4),
        nn.Linear(256, num_classes),
    )
    return model


def build_vit_small(
    num_classes: int = NUM_CLASSES,
    pretrained: bool = False,
    unfreeze_last_n: int = 4,
) -> nn.Module:
    """ViT-Small (patch16, 224x224) with last N blocks, final norm, and head trainable."""
    model = timm.create_model(
        "vit_small_patch16_224",
        pretrained=pretrained,
        num_classes=num_classes,
    )
    for p in model.parameters():
        p.requires_grad = False
    for blk in model.blocks[-unfreeze_last_n:]:
        for p in blk.parameters():
            p.requires_grad = True
    for p in model.norm.parameters():
        p.requires_grad = True
    in_features = model.head.in_features
    model.head = nn.Sequential(
        nn.Dropout(0.2),
        nn.Linear(in_features, num_classes),
    )
    return model


def build_model(slug: str, num_classes: int = NUM_CLASSES, pretrained: bool = False) -> nn.Module:
    """Factory function returning any of the 4 project models by slug."""
    if slug == "mlp":
        return MLPBaseline(num_classes=num_classes, img_size=MLP_IMG_SIZE)
    if slug == "customcnn":
        return CustomCNN(num_classes=num_classes)
    if slug == "resnet50":
        return build_resnet50(num_classes=num_classes, pretrained=pretrained)
    if slug == "vit_small":
        return build_vit_small(num_classes=num_classes, pretrained=pretrained, unfreeze_last_n=4)
    raise ValueError(f"Unknown model slug: {slug!r}")


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Return (total_params, trainable_params)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
