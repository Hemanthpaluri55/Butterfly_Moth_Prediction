
import torch
import torch.nn as nn
from torchvision import models


class EfficientNetB0(nn.Module):

    def __init__(self, num_classes=100, pretrained=True):

        super(EfficientNetB0, self).__init__()

        # Load EfficientNet-B0
        weights = (
            models.EfficientNet_B0_Weights.DEFAULT
            if pretrained else None
        )

        self.network = models.efficientnet_b0(
            weights=weights
        )

        # Freeze feature extraction layers initially
        for param in self.network.features.parameters():
            param.requires_grad = False

        # Get classifier input features
        input_features = self.network.classifier[1].in_features

        # Replace original classifier
        self.network.classifier[1] = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(input_features, num_classes)
        )

        # Enable classifier training
        for param in self.network.classifier.parameters():
            param.requires_grad = True

    def unfreeze_last_block(self):

        # Unfreeze the final feature extraction block
        for param in self.network.features[-1].parameters():
            param.requires_grad = True

    def forward(self, x):

        return self.network(x)
