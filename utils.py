import torch
from sklearn.metrics import recall_score
import numpy as np

def accuracy(model, loader):
    """Compute accuracy."""
    correct = 0
    total = 0
    model.eval()
    with torch.no_grad():
        for inputs, labels in loader:
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return correct / total

def sensitivity(model, loader):
    """Compute sensitivity (recall) - assume multi-class, macro average."""
    all_preds = []
    all_labels = []
    model.eval()
    with torch.no_grad():
        for inputs, labels in loader:
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    return recall_score(all_labels, all_preds, average='macro')