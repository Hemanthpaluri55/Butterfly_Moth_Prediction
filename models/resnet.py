
import torch
import torch.nn as nn
from torchvision import models


class ResNet18(nn.Module):

    def __init__(self, num_classes=100, pretrained=True):

        super(ResNet18, self).__init__()

        # Load ImageNet pretrained ResNet18
        weights = (
            models.ResNet18_Weights.DEFAULT
            if pretrained else None
        )

        self.network = models.resnet18(weights=weights)

        # Freeze the complete pretrained backbone initially
        for param in self.network.parameters():
            param.requires_grad = False

        # Replace final classification layer
        input_features = self.network.fc.in_features

        self.network.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(input_features, num_classes)
        )

        # Enable training of the classification head
        for param in self.network.fc.parameters():
            param.requires_grad = True

    def unfreeze_layer4(self):

        # Fine-tune the final residual block
        for param in self.network.layer4.parameters():
            param.requires_grad = True

    def forward(self, x):

        return self.network(x)


if __name__ == "__main__":

    model = ResNet18(
        num_classes=100,
        pretrained=False
    )

    sample_input = torch.randn(4, 3, 224, 224)

    output = model(sample_input)

    print("Improved ResNet18 Verification")
    print("--------------------------------")

    print("Input shape:", sample_input.shape)
    print("Output shape:", output.shape)

    total_parameters = sum(
        p.numel() for p in model.parameters()
    )

    trainable_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("Total parameters:", total_parameters)
    print("Initially trainable parameters:", trainable_parameters)

    model.unfreeze_layer4()

    trainable_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("Trainable after unfreezing layer4:", trainable_parameters)
