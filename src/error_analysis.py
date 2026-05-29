import os
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# =========================
# Config
# =========================
CSV_PATH = os.path.join("..", "data", "dataset_with_images.csv")
LABEL_COL = "time_of_day"
IMAGE_COL = "image_path"

RANDOM_STATE = 42
TEST_SIZE = 0.20

BATCH_SIZE = 32
EPOCHS = 8
IMG_SIZE = 128

BEST_LR = 1e-3        # من نتيجتك
MAX_ERRORS_TO_SHOW = 20
SHOW_SECONDS = 1.5

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# =========================
# Helpers
# =========================
def clean_time_of_day(s: pd.Series) -> pd.Series:
    s = (
        s.astype(str)
         .str.replace(r"\s+", " ", regex=True)
         .str.strip()
         .str.lower()
    )
    s = s.replace({"daytime": "afternoon", "sunset": "evening"})
    return s.str.title()


class TravelDataset(Dataset):
    def __init__(self, df, base_dir, image_col, transform=None):
        self.df = df.reset_index(drop=True)
        self.base_dir = base_dir
        self.image_col = image_col
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        rel_path = str(row[self.image_col])

        img_path = rel_path
        if not os.path.isabs(img_path):
            img_path = os.path.join(self.base_dir, img_path)

        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)

        y = int(row["label"])
        return img, y, rel_path  # رجّع المسار كمان


class SimpleCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 64x64

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 32x32

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 16x16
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


def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss = 0.0
    for x, y, _ in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)

        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * x.size(0)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def predict_all(model, loader):
    model.eval()
    all_true, all_pred, all_paths = [], [], []

    for x, y, paths in loader:
        x = x.to(DEVICE)
        logits = model(x)
        preds = torch.argmax(logits, dim=1).cpu().numpy()

        all_true.extend(y.numpy().tolist())
        all_pred.extend(preds.tolist())
        all_paths.extend(list(paths))

    return np.array(all_true), np.array(all_pred), all_paths


def show_error_images(error_rows, base_dir, seconds=1.5):
    for i, row in enumerate(error_rows, start=1):
        img_path = row["image_path"]
        if not os.path.isabs(img_path):
            img_path = os.path.join(base_dir, img_path)

        try:
            img = Image.open(img_path).convert("RGB")
        except Exception:
            print(f"❌ Can't open: {img_path}")
            continue

        plt.figure()
        plt.imshow(img)
        plt.title(f"[{i}] True: {row['true_label']} | Pred: {row['pred_label']}")
        plt.axis("off")
        plt.show(block=False)
        plt.pause(seconds)
        plt.close()


def main():
    print(f"Using device: {DEVICE}")
    base_dir = os.path.abspath("..")  # project root when running from scripts/

    # Load + clean
    df = pd.read_csv(CSV_PATH)
    df[LABEL_COL] = clean_time_of_day(df[LABEL_COL])

    allowed = {"Morning", "Afternoon", "Evening", "Night"}
    df = df[df[LABEL_COL].isin(allowed)].dropna(subset=[IMAGE_COL, LABEL_COL]).copy()

    le = LabelEncoder()
    df["label"] = le.fit_transform(df[LABEL_COL])

    train_df, test_df = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df["label"]
    )

    # Transforms (نفس اللي بالـ CNN)
    train_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
    ])
    test_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
    ])

    train_ds = TravelDataset(train_df, base_dir, IMAGE_COL, transform=train_tf)
    test_ds = TravelDataset(test_df, base_dir, IMAGE_COL, transform=test_tf)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # Train BEST CNN once
    num_classes = len(le.classes_)
    model = SimpleCNN(num_classes).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=BEST_LR)
    criterion = nn.CrossEntropyLoss()

    print(f"\nTraining BEST SimpleCNN (lr={BEST_LR}) for {EPOCHS} epochs...\n")
    for epoch in range(1, EPOCHS + 1):
        loss = train_one_epoch(model, train_loader, optimizer, criterion)
        print(f"Epoch {epoch}/{EPOCHS} - loss: {loss:.4f}")

    # Predict + metrics
    y_true, y_pred, paths = predict_all(model, test_loader)
    acc = accuracy_score(y_true, y_pred)

    print("\n" + "=" * 60)
    print(f"✅ Best CNN Test Accuracy: {acc:.4f}")
    print("Confusion matrix (rows=true, cols=pred):")
    print(confusion_matrix(y_true, y_pred))
    print("\nClassification report:")
    print(classification_report(
        y_true, y_pred,
        target_names=le.classes_,
        digits=4,
        zero_division=0
    ))

    # Collect error examples
    idx_errors = np.where(y_true != y_pred)[0]
    print(f"\nTotal errors in test set: {len(idx_errors)}")

    # Build rows for displaying
    error_rows = []
    for i in idx_errors[:MAX_ERRORS_TO_SHOW]:
        error_rows.append({
            "image_path": paths[i],
            "true_label": le.classes_[y_true[i]],
            "pred_label": le.classes_[y_pred[i]],
        })

    if len(error_rows) == 0:
        print("🎉 No misclassifications to show!")
        return

    print(f"\nShowing first {len(error_rows)} misclassified images...")
    show_error_images(error_rows, base_dir, seconds=SHOW_SECONDS)

    print("\nDone ✅")


if __name__ == "__main__":
    main()
