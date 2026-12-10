
import torch
from models.efficientnet import EfficientNetB0

DEVICE = torch.device("cpu")

print("=" * 50)
print("EFFICIENTNET-B0 MODEL VERIFICATION")
print("=" * 50)

# Use pretrained=False for architecture testing.
# This avoids downloading ImageNet weights during this test.
model = EfficientNetB0(
    num_classes=100,
    pretrained=False
)

model = model.to(DEVICE)

# Test input
dummy_input = torch.randn(2, 3, 224, 224)

# Forward pass
model.eval()

with torch.no_grad():
    output = model(dummy_input)

print("Input shape:", dummy_input.shape)
print("Output shape:", output.shape)

# Parameter counts
total_params = sum(
    p.numel() for p in model.parameters()
)

trainable_params = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)

print("Total parameters:", f"{total_params:,}")
print("Initially trainable parameters:", f"{trainable_params:,}")

# Test fine-tuning
model.unfreeze_last_block()

trainable_after = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)

print("Trainable after unfreezing last block:", f"{trainable_after:,}")

print("\nEfficientNet-B0 verification successful!")
