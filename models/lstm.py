
import torch
import torch.nn as nn
from torchvision import models


class CNNLSTM(nn.Module):
    def __init__(
        self,
        num_classes=100,
        hidden_size=256,
        num_layers=1,
        pretrained=True
    ):
        super(CNNLSTM, self).__init__()

        # Load pretrained ResNet18
        weights = (
            models.ResNet18_Weights.DEFAULT
            if pretrained else None
        )

        backbone = models.resnet18(weights=weights)

        # Extract convolutional feature layers
        self.feature_extractor = nn.Sequential(
            *list(backbone.children())[:-2]
        )

        # Freeze CNN parameters
        for param in self.feature_extractor.parameters():
            param.requires_grad = False

        # LSTM layer
        self.lstm = nn.LSTM(
            input_size=512,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )

        # Classification layers
        self.dropout = nn.Dropout(0.4)

        self.fc = nn.Linear(
            hidden_size,
            num_classes
        )

    def train(self, mode=True):
        super().train(mode)

        # Keep frozen feature extractor in evaluation mode
        self.feature_extractor.eval()

        return self

    def forward(self, x):

        # Extract image features
        with torch.no_grad():
            features = self.feature_extractor(x)

        # Convert feature map into a sequence
        # [B, 512, 7, 7] -> [B, 7, 512]
        sequence = features.mean(dim=3).permute(0, 2, 1)

        # Process sequence using LSTM
        lstm_output, (hidden, cell) = self.lstm(sequence)

        # Select final hidden state
        final_output = hidden[-1]

        # Classification
        output = self.dropout(final_output)
        output = self.fc(output)

        return output
