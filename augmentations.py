from torchvision import transforms
import torch

class CustomAugmentation(transforms.Compose):
    """Custom data augmentations for improving generalization and handling imbalance."""
    def __init__(self):
        super(CustomAugmentation, self).__init__([
            transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.RandomRotation(15),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),  # ImageNet norms
        ])

# For imbalance: In training, can use WeightedRandomSampler in data loader (handled in data.py)