import torch
from model import LSTMClassifier

model = LSTMClassifier()
dummy_x = torch.randn(64, 28, 28)
output = model(dummy_x)
print(output.shape)