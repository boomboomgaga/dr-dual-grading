import torch
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from torchvision import datasets, transforms
from augmentations import CustomAugmentation
import numpy as np

class MergedDataset(Dataset):
    """Placeholder for merged diverse datasets."""
    def __init__(self, dataset1, dataset2, transform=None):
        self.dataset = ConcatDataset([dataset1, dataset2])  # Merge multiple datasets
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        img, label = self.dataset[idx]
        if self.transform:
            img = self.transform(img)
        return img, label

# Handle imbalance: Compute class weights
def get_class_weights(dataset):
    labels = [label for _, label in dataset]
    class_counts = np.bincount(labels)
    weights = 1. / class_counts
    return torch.tensor(weights / weights.sum(), dtype=torch.float)

# Example loaders
# Assume dataset1 and dataset2 are like ImageFolder datasets
# train_dataset = MergedDataset(dataset1, dataset2, CustomAugmentation())
# class_weights = get_class_weights(train_dataset)
# sampler = torch.utils.data.WeightedRandomSampler(class_weights, len(train_dataset))
# train_loader = DataLoader(train_dataset, batch_size=32, sampler=sampler)