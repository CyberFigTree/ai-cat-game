"""
CatCNN — Tiny convolutional neural network for behavioral cloning.
Input:  84x84x3 game screenshot
Output: 4 actions (up, down, left, right)

Total params: ~50k (< 1MB saved)
"""

import torch
import torch.nn as nn


class CatCNN(nn.Module):
    def __init__(self, num_actions=4):
        super().__init__()
        
        self.features = nn.Sequential(
            # Layer 1: 84x84x3 -> 20x20x16
            nn.Conv2d(3, 16, kernel_size=8, stride=4),
            nn.ReLU(),
            
            # Layer 2: 20x20x16 -> 9x9x32
            nn.Conv2d(16, 32, kernel_size=4, stride=2),
            nn.ReLU(),
            
            # Layer 3: 9x9x32 -> 7x7x32
            nn.Conv2d(32, 32, kernel_size=3, stride=1),
            nn.ReLU(),
        )
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, num_actions),
        )
    
    def forward(self, x):
        """x: (batch, 3, 84, 84) float tensor, values 0-1"""
        x = self.features(x)
        x = self.classifier(x)
        return x


if __name__ == "__main__":
    # Quick test
    model = CatCNN()
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model has {total_params:,} parameters")
    
    dummy = torch.randn(1, 3, 84, 84)
    out = model(dummy)
    print(f"Input shape:  {dummy.shape}")
    print(f"Output shape: {out.shape}")
    print(f"Output:       {out.detach().numpy()}")
