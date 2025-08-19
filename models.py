import torch
import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

class DualBranchModel(nn.Module):
    """Dual-branch model combining ResNet50 and EfficientNetB0."""
    def __init__(self, num_classes=4):  # Assume 4 classes for stage grading
        super(DualBranchModel, self).__init__()
        # ResNet50 branch
        self.resnet = resnet50(weights=ResNet50_Weights.DEFAULT)
        self.resnet.fc = nn.Identity()  # Remove final FC layer to get features (2048 dims)
        
        # EfficientNetB0 branch
        self.effnet = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
        self.effnet.classifier = nn.Identity()  # Remove classifier to get features (1280 dims)
        
        # Combined classifier
        combined_features = 2048 + 1280
        self.classifier = nn.Sequential(
            nn.Linear(combined_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        # ResNet branch
        res_features = self.resnet(x)
        
        # EfficientNet branch
        eff_features = self.effnet(x)
        
        # Concatenate features
        combined = torch.cat([res_features, eff_features], dim=1)
        
        # Classify
        out = self.classifier(combined)
        return out