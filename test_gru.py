
import torch
from models.gru import CNNGRU

device = torch.device("cpu")

# Create model
model = CNNGRU(
    num_classes=100,
    hidden_size=256,
    num_layers=1,
    pretrained=True
).to(device)

# Test input
dummy_input = torch.randn(2, 3, 224, 224)

# Forward pass
model.eval()

with torch.no_grad():
    output = model(dummy_input)

# Model information
total_params = sum(
    p.numel() for p in model.parameters()
)

trainable_params = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)

print("GRU MODEL VERIFICATION")
print("----------------------")
print("Input shape:", dummy_input.shape)
print("Output shape:", output.shape)
print("Total parameters:", total_params)
print("Trainable parameters:", trainable_params)
print("Device:", device)
print("Model test successful!")
