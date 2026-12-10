
import torch
from models.lstm import CNNLSTM

device = torch.device("cpu")

model = CNNLSTM(
    num_classes=100,
    hidden_size=256,
    num_layers=1,
    pretrained=True
).to(device)

dummy_input = torch.randn(2, 3, 224, 224)

model.eval()

with torch.no_grad():
    output = model(dummy_input)

total_params = sum(
    p.numel() for p in model.parameters()
)

trainable_params = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)

print("LSTM MODEL VERIFICATION")
print("-----------------------")
print("Input shape:", dummy_input.shape)
print("Output shape:", output.shape)
print("Total parameters:", total_params)
print("Trainable parameters:", trainable_params)
print("Device:", device)
print("Model test successful!")
