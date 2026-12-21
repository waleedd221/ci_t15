from torch import nn
from torchvision.models import efficientnet_b0


def build_efficientnet(num_classes=10):
    model = efficientnet_b0(weights=None)

    # Preserve spatial details for 64x64 inputs
    model.features[0][0].stride = (1, 1)

    # Adapt classification head
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)

    return model
