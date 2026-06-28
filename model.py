"""
EmotionCNN — PyTorch CNN model for facial emotion recognition.

Architecture matches the pre-trained FER-2013 weights (best_fer2013_weights.pkl).
Input:  1×48×48 grayscale face image
Output: 7-class softmax (Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral)
"""

import torch
import torch.nn as nn


class EmotionCNN(nn.Module):
    """
    3-block CNN for facial emotion recognition, trained on FER-2013.

    Architecture:
        block1: Conv2d(1→64) → BN → ReLU → Conv2d(64→64) → BN → ReLU → MaxPool → Dropout
        block2: Conv2d(64→128) → BN → ReLU → Conv2d(128→128) → BN → ReLU → MaxPool → Dropout
        block3: Conv2d(128→256) → BN → ReLU → Conv2d(256→256) → BN → ReLU → MaxPool → Dropout
        classifier: Flatten → Linear(9216→1024) → BN1d → ReLU → Dropout → Dropout → Linear(1024→7)

    Spatial progression: 48×48 → 24×24 → 12×12 → 6×6 → flatten (256×6×6 = 9216)
    """

    # FER-2013 emotion labels in class-index order
    EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]

    def __init__(self, num_classes: int = 7, dropout: float = 0.25):
        super().__init__()

        # --- Convolutional blocks ---
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1),   # 0: Conv2d
            nn.BatchNorm2d(64),                             # 1: BatchNorm2d
            nn.ReLU(inplace=True),                          # 2: ReLU
            nn.Conv2d(64, 64, kernel_size=3, padding=1),   # 3: Conv2d
            nn.BatchNorm2d(64),                             # 4: BatchNorm2d
            nn.ReLU(inplace=True),                          # 5: ReLU
            nn.MaxPool2d(kernel_size=2, stride=2),          # 6: MaxPool2d  → 48→24
            nn.Dropout(dropout),                            # 7: Dropout
        )

        self.block2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),  # 0: Conv2d
            nn.BatchNorm2d(128),                            # 1: BatchNorm2d
            nn.ReLU(inplace=True),                          # 2: ReLU
            nn.Conv2d(128, 128, kernel_size=3, padding=1), # 3: Conv2d
            nn.BatchNorm2d(128),                            # 4: BatchNorm2d
            nn.ReLU(inplace=True),                          # 5: ReLU
            nn.MaxPool2d(kernel_size=2, stride=2),          # 6: MaxPool2d  → 24→12
            nn.Dropout(dropout),                            # 7: Dropout
        )

        self.block3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1), # 0: Conv2d
            nn.BatchNorm2d(256),                            # 1: BatchNorm2d
            nn.ReLU(inplace=True),                          # 2: ReLU
            nn.Conv2d(256, 256, kernel_size=3, padding=1), # 3: Conv2d
            nn.BatchNorm2d(256),                            # 4: BatchNorm2d
            nn.ReLU(inplace=True),                          # 5: ReLU
            nn.MaxPool2d(kernel_size=2, stride=2),          # 6: MaxPool2d  → 12→6
            nn.Dropout(dropout),                            # 7: Dropout
        )

        # --- Classifier head ---
        # After block3: 256 channels × 6 × 6 spatial = 9216 features
        self.classifier = nn.Sequential(
            nn.Flatten(),                                   # 0: Flatten
            nn.Linear(256 * 6 * 6, 1024),                  # 1: Linear
            nn.BatchNorm1d(1024),                           # 2: BatchNorm1d
            nn.ReLU(inplace=True),                          # 3: ReLU
            nn.Dropout(0.5),                                # 4: Dropout
            nn.Linear(1024, num_classes),                   # 5: Linear → 7 classes
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (batch, 1, 48, 48) — grayscale face images.

        Returns:
            Raw logits of shape (batch, 7).
        """
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.classifier(x)
        return x
