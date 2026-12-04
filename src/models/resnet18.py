"""ImageNet-pretrained reference classifier for Team T15."""
from torch import nn
from torchvision.models import resnet18, ResNet18_Weights

IMAGENET_NORMALIZATION = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))


def build_resnet18(num_classes=10, pretrained=True):
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    return model
