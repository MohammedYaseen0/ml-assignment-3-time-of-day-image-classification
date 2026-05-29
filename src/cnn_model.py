from pathlib import Path
import os
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix


# ----------------------
# Project Paths
# ----------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "dataset_with_images.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

LABEL_COL = "time_of_day"
IMAGE_COL = "image_path"

# ----------------------
# Config
# ----------------------
RANDOM_STATE = 42
TEST_SIZE = 0.20
BATCH_SIZE = 32
EPOCHS = 8
IMG_SIZE = 128  # Resize images to 128x128
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ----------------------
# Helpers
# ----------------------
def clean_time_of_day(series):
    """Normalize labels to standard format."""
    series = (
        series.astype(str)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
        .str.lower()
    )
    series = series.replace({"daytime": "afternoon", "sunset": "evening"})
    return series.str.title()


class TravelDataset(Dataset):
    """PyTorch Dataset for travel images."""

    def __init__(self, df, base_dir, label_col, image_col, transform=None):
        self.df = df.reset_index(drop=True)
        self.base_dir = base_dir
        self.label_col = label_col
        self.image_col = image_col
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = Path(row[self.image_col])
        if not img_path.is_absolute():
            img_path = self.base_dir / img_path

        if not img_path.exists():
            raise FileNotFoundError(f"Image not found: {img_path}")

        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)

        y = int(row["label"])
        return img, y


class SimpleCNN(nn.Module):
    """Simple CNN model for classification."""

    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 16 * 16, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


# ----------------------
# Training and Evaluation
# ----------------------
def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss = 0.0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * x.size(0)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    y_true, y_pred = [], []
    for x, y in loader:
        x = x.to(DEVICE)
        logits = model(x)
        preds = torch.argmax(logits, dim=1).cpu().numpy()
        y_true.extend(y.numpy().tolist())
        y_pred.extend(preds.tolist())
    return np.array(y_true), np.array(y_pred)


# ----------------------
# Main
# ----------------------
def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\nRun download_images.py first."
        )

    df = pd.read_csv(DATA_PATH)
    df[LABEL_COL] = clean_time_of_day(df[LABEL_COL])

    allowed_labels = {"Morning", "Afternoon", "Evening", "Night"}
    df = df[df[LABEL_COL].isin(allowed_labels)].dropna(subset=[IMAGE_COL, LABEL_COL]).copy()

    print("✅ Cleaned label counts:")
    print(df[LABEL_COL].value_counts(), "\n")

    le = LabelEncoder()
    df["label"] = le.fit_transform(df[LABEL_COL])
    num_classes = len(le.classes_)
    print("Classes:", list(le.classes_), "\n")

    train_df, test_df = train_test_split(
        df, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=df["label"]
    )

    train_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
    ])
    test_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
    ])

    train_ds = TravelDataset(train_df, PROJECT_ROOT, LABEL_COL, IMAGE_COL, transform=train_tf)
    test_ds = TravelDataset(test_df, PROJECT_ROOT, LABEL_COL, IMAGE_COL, transform=test_tf)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    learning_rates = [1e-2, 5e-3, 1e-3, 1e-4]

    best_acc = -1
    best_lr = None
    results_text = []

    for lr in learning_rates:
        print("="*60)
        print(f"Training SimpleCNN with lr={lr}")

        model = SimpleCNN(num_classes).to(DEVICE)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()

        for epoch in range(1, EPOCHS+1):
            loss = train_one_epoch(model, train_loader, optimizer, criterion)
            print(f"Epoch {epoch}/{EPOCHS} - loss: {loss:.4f}")

        y_true, y_pred = evaluate(model, test_loader)
        acc = accuracy_score(y_true, y_pred)

        print(f"\n✅ Test Accuracy (lr={lr}): {acc:.4f}")
        print("Confusion matrix (rows=true, cols=pred):")
        print(confusion_matrix(y_true, y_pred), "\n")

        results_text.append(f"LR={lr} | Test Acc={acc:.4f}\nConfusion Matrix:\n{confusion_matrix(y_true, y_pred)}\n")

        if acc > best_acc:
            best_acc = acc
            best_lr = lr

    summary = f"Best CNN lr: {best_lr} | Accuracy: {best_acc:.4f}\n"
    print("="*60)
    print(summary)
    results_text.append(summary)

    results_path = OUTPUT_DIR / "cnn_results.txt"
    with open(results_path, "w", encoding="utf-8") as f:
        f.write("\n".join(results_text))

    print(f"✅ CNN results saved in: {results_path}")
    print("Done")


if __name__ == "__main__":
    main()