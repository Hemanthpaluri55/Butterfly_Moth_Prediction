
import torch
from models.mlp import MLP

model = MLP(num_classes=100, image_size=64)

sample_input = torch.randn(4, 3, 64, 64)

output = model(sample_input)

print("=" * 40)
print("MLP MODEL TEST")
print("=" * 40)

print("Input shape:", sample_input.shape)
print("Output shape:", output.shape)

print("Number of parameters:",
      sum(p.numel() for p in model.parameters()))

print("Predicted class indices:", output.argmax(dim=1).tolist())

print("\nMLP model working successfully!")
