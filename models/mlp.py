
import torch
import torch.nn as nn


class MLP(nn.Module):

    def __init__(self, num_classes=100, image_size=64):
        super(MLP, self).__init__()

        input_features = 3 * image_size * image_size

        self.network = nn.Sequential(

            nn.Flatten(),

            nn.Linear(input_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.network(x)

class ImprovedMLP(nn.Module):

    def __init__(self, num_classes=100, image_size=64):
        super(ImprovedMLP, self).__init__()

        input_features = 3 * image_size * image_size

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_features, 1024),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        return self.network(x)
