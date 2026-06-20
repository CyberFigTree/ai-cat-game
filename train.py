"""
Train the cat brain!

Usage: python train.py
       python train.py --epochs 20
       python train.py --data-dir data

Loads frames + actions from the data/ folder and trains the CNN.
Saves the model to cat_brain.pt when done.
"""

import os
import sys
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from model import CatCNN

class CatDataset(Dataset):
    """Loads recorded frame-action pairs."""
    
    def __init__(self, data_dir="data"):
        self.frames_dir = os.path.join(data_dir, "frames")
        actions_file = os.path.join(data_dir, "actions.csv")
        
        if not os.path.exists(actions_file):
            print(f"ERROR: No training data found at {actions_file}")
            print("Play the game first: python game.py")
            sys.exit(1)
        
        # Load actions CSV
        self.samples = []
        with open(actions_file, "r") as f:
            next(f)  # skip header
            for line in f:
                line = line.strip()
                if line:
                    frame_id, action = line.split(",")
                    frame_path = os.path.join(self.frames_dir, f"{frame_id}.npy")
                    if os.path.exists(frame_path):
                        self.samples.append((frame_path, int(action)))
        
        if len(self.samples) == 0:
            print("ERROR: No valid frame-action pairs found.")
            print("Play the game first: python game.py")
            sys.exit(1)
        
        print(f"Loaded {len(self.samples)} frame-action pairs")
        
        # Show action distribution
        actions = [s[1] for s in self.samples]
        action_names = ["up", "down", "left", "right"]
        for i, name in enumerate(action_names):
            count = actions.count(i)
            pct = count / len(actions) * 100
            bar = "█" * int(pct / 2)
            print(f"  {name:>5}: {count:>5} ({pct:5.1f}%) {bar}")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        frame_path, action = self.samples[idx]
        frame = np.load(frame_path).astype(np.float32) / 255.0  # normalize
        frame = np.transpose(frame, (2, 0, 1))  # (H,W,3) -> (3,H,W)
        return torch.FloatTensor(frame), torch.LongTensor([action]).squeeze()


def train(data_dir="data", epochs=10, batch_size=64, lr=0.001):
    """Train the model."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load data
    dataset = CatDataset(data_dir)
    
    # Split into train/val (90/10)
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_set, val_set = random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    
    print(f"Train: {train_size}, Validation: {val_size}")
    
    # Create model
    model = CatCNN(num_actions=4).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {total_params:,}")
    print()
    
    best_val_acc = 0
    
    for epoch in range(epochs):
        # --- Train ---
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0
        
        for frames, actions in train_loader:
            frames, actions = frames.to(device), actions.to(device)
            
            optimizer.zero_grad()
            logits = model(frames)
            loss = criterion(logits, actions)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * frames.size(0)
            train_correct += (logits.argmax(1) == actions).sum().item()
            train_total += frames.size(0)
        
        train_acc = train_correct / train_total * 100
        
        # --- Validate ---
        model.eval()
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for frames, actions in val_loader:
                frames, actions = frames.to(device), actions.to(device)
                logits = model(frames)
                val_correct += (logits.argmax(1) == actions).sum().item()
                val_total += frames.size(0)
        
        val_acc = val_correct / max(val_total, 1) * 100
        avg_loss = train_loss / train_total
        
        # Progress bar
        bar = "█" * int(train_acc / 2) + "░" * (50 - int(train_acc / 2))
        print(f"Epoch {epoch+1:>2}/{epochs}  loss: {avg_loss:.4f}  "
              f"train: {train_acc:5.1f}%  val: {val_acc:5.1f}%  {bar}")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "cat_brain.pt")
    
    print(f"\nDone! Best validation accuracy: {best_val_acc:.1f}%")
    print(f"Model saved to: cat_brain.pt")
    print(f"\nNext step: python game.py --ai")


if __name__ == "__main__":
    # Parse simple args
    epochs = 10
    data_dir = "data"
    
    for i, arg in enumerate(sys.argv[1:], 1):
        if arg == "--epochs" and i < len(sys.argv) - 1:
            epochs = int(sys.argv[i + 1])
        if arg == "--data-dir" and i < len(sys.argv) - 1:
            data_dir = sys.argv[i + 1]
    
    train(data_dir=data_dir, epochs=epochs)
