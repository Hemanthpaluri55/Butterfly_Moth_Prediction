
import torch
from models.cnn import CNN

model = CNN(num_classes=100)

sample_input = torch.randn(4, 3, 64, 64)

output = model(sample_input)

print("=" * 40)
print("CNN MODEL TEST")
print("=" * 40)

print("Input shape:", sample_input.shape)
print("Output shape:", output.shape)

print(
    "Number of parameters:",
    sum(p.numel() for p in model.parameters())
)

print("Predicted class indices:", output.argmax(dim=1).tolist())

print("\nCNN model working successfully!")
