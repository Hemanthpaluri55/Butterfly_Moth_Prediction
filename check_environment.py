
import torch
import torchvision
import numpy
import pandas
import matplotlib
import sklearn
import streamlit
import PIL

print("=" * 45)
print("BUTTERFLY MOTH PROJECT")
print("ENVIRONMENT VERIFICATION")
print("=" * 45)

print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("NumPy:", numpy.__version__)
print("Pandas:", pandas.__version__)
print("Matplotlib:", matplotlib.__version__)
print("Scikit-learn:", sklearn.__version__)
print("Streamlit:", streamlit.__version__)

print("-" * 45)

print("CUDA Available:", torch.cuda.is_available())

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Selected Device:", device)

x = torch.randn(3, 3)

print("\nPyTorch Tensor Test:")
print(x)

print("\nEnvironment setup successful!")
