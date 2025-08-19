import torch
import torch.optim as optim
from model import DualBranchModel
from loss import FocalLoss
from data import MergedDataset, get_class_weights, CustomAugmentation
from utils import accuracy, sensitivity
from torchvision import datasets

def train_model(num_epochs=50, lr=0.001):
    model = DualBranchModel(num_classes=4)
    criterion = FocalLoss(alpha=1.0, gamma=2.0)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
    
    # Placeholder datasets (replace with actual paths)
    dataset1 = datasets.ImageFolder('path/to/dataset1', transform=CustomAugmentation())
    dataset2 = datasets.ImageFolder('path/to/dataset2', transform=CustomAugmentation())
    train_dataset = MergedDataset(dataset1, dataset2)
    class_weights = get_class_weights(train_dataset)
    sampler = torch.utils.data.WeightedRandomSampler(class_weights, len(train_dataset))
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=32, sampler=sampler)
    
    # Val loader (placeholder)
    val_loader = torch.utils.data.DataLoader(datasets.ImageFolder('path/to/val'), batch_size=32)
    
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for inputs, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        
        scheduler.step()
        
        # Validation
        model.eval()
        val_acc = accuracy(model, val_loader)
        val_sens = sensitivity(model, val_loader)
        print(f"Epoch {epoch+1}: Loss {running_loss/len(train_loader):.4f}, Acc {val_acc:.4f}, Sens {val_sens:.4f}")

# Usage: train_model()