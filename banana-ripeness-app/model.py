"""Model klasifikasi kematangan pisang: MobileNetV2 (ImageNet) hasil fine-tuning (Exp 6B).

Arsitektur identik dengan notebook Experiment 6:
    backbone = torchvision MobileNetV2 (classifier ImageNet dibuang)
    head     = Dropout(0.5) -> Linear(1280, 4)
Bobot berada di weights/exp6b_fine_tuning.pth.
"""
import os

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_PATH = os.path.join(HERE, 'weights', 'exp6b_fine_tuning.pth')
CLASSES = ['overripe', 'ripe', 'rotten', 'unripe']
IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Urutan label sama dengan torchvision ImageFolder (alfabetis) pada notebook.
LABEL_TEXT = {
    'overripe': 'Terlalu matang',
    'ripe': 'Matang',
    'rotten': 'Busuk',
    'unripe': 'Mentah',
}

EVAL_TF = transforms.Compose([
    transforms.Lambda(lambda im: im.convert('RGB')),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


class MobileNetV2TL(nn.Module):
    def __init__(self, num_classes=len(CLASSES), head_dropout=0.5):
        super().__init__()
        self.backbone = models.mobilenet_v2(weights=None)
        in_features = self.backbone.classifier[1].in_features  # 1280
        self.backbone.classifier = nn.Identity()
        self.head = nn.Sequential(nn.Dropout(p=head_dropout), nn.Linear(in_features, num_classes))

    def forward(self, x):
        return self.head(self.backbone(x))


def load_model(weights_path=WEIGHTS_PATH, device='cpu'):
    model = MobileNetV2TL()
    state = torch.load(weights_path, map_location=device)
    model.load_state_dict(state)
    model.to(device).eval()
    return model


@torch.no_grad()
def predict_pil(model, image):
    """Kembalikan (label, probabilitas per kelas dalam dict) untuk satu citra PIL."""
    x = EVAL_TF(image).unsqueeze(0)
    probs = torch.softmax(model(x), dim=1)[0].tolist()
    best = max(range(len(CLASSES)), key=lambda i: probs[i])
    return CLASSES[best], {c: float(p) for c, p in zip(CLASSES, probs)}


def predict_path(model, path):
    return predict_pil(model, Image.open(path))
