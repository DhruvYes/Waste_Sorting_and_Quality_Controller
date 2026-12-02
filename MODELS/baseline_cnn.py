import torch
import torch.nn as nn

class BaselineCustomCNN(nn.Module):
    """
    3-Layer Custom CNN Baseline without pre-trained weights.
    Used for empirical comparison against MobileNetV2 Transfer Learning
    as required by the Semester V PBL Evaluation Guidelines.
    """
    def __init__(self, num_classes=10):
        super(BaselineCustomCNN, self).__init__()
        self.features = nn.Sequential(
            # Conv Layer 1
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # 224 -> 112

            # Conv Layer 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # 112 -> 56

            # Conv Layer 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)   # 56 -> 28
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((4, 4)), # 128 x 4 x 4 = 2048
            nn.Flatten(),
            nn.Linear(2048, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

if __name__ == '__main__':
    model = BaselineCustomCNN(num_classes=10)
    dummy_input = torch.randn(2, 3, 224, 224)
    out = model(dummy_input)
    print("Baseline CNN instantiated successfully!")
    print(f"Input shape: {dummy_input.shape} -> Output logits shape: {out.shape}")
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total Trainable Parameters: {total_params:,}")
