import os
import random
from glob import glob
import cv2
import numpy as np
import segmentation_models_pytorch as smp
import kagglehub
import torch
import torchmetrics
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, WeightedRandomSampler
from src.training.dataset import (
    BrainTumorDataset,
    get_train_transform,
    get_val_test_transform,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


def evaluate_tm(model, data_loader, metric):
    model.eval()
    metric.reset()
    with torch.no_grad():
        for X_batch, y_batch in data_loader:
            X_batch = X_batch.to(device)
            y_batch = (y_batch.to(device) > 0).long()
            y_pred = torch.sigmoid(model(X_batch))
            metric.update(y_pred, y_batch)
    return metric.compute()


def train(model, optimizer, loss_fn, metric, train_loader, valid_loader,
          n_epochs, patience=2, factor=0.5, early_stopping_patience=7,
          save_path="models/best.pt"):
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", patience=patience, factor=factor
    )
    history = {"train_losses": [], "train_metrics": [], "valid_metrics": []}
    best_val_metric = 0.0
    counter = 0
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    for epoch in range(n_epochs):
        total_loss = 0.0
        metric.reset()
        model.train()

        for index, (X_batch, y_batch) in enumerate(train_loader):
            X_batch = X_batch.to(device)
            y_batch_loss = (y_batch.to(device) > 0).float()
            y_batch_metric = (y_batch.to(device) > 0).long()

            optimizer.zero_grad()
            y_pred = model(X_batch)
            loss = loss_fn(y_pred, y_batch_loss)
            total_loss += loss.item()
            loss.backward()
            optimizer.step()

            metric.update(torch.sigmoid(y_pred), y_batch_metric)
            train_metric = metric.compute().item()
            print(f"\rBatch {index + 1}/{len(train_loader)}, "
                  f"loss={total_loss / (index + 1):.4f}, "
                  f"train_metric={train_metric:.2%}", end="")

        history["train_losses"].append(total_loss / len(train_loader))
        history["train_metrics"].append(train_metric)

        val_metric = evaluate_tm(model, valid_loader, metric).item()
        history["valid_metrics"].append(val_metric)
        scheduler.step(val_metric)

        print(f"\rEpoch {epoch + 1}/{n_epochs},                      "
              f"train loss: {history['train_losses'][-1]:.4f}, "
              f"train metric: {history['train_metrics'][-1]:.2%}, "
              f"valid metric: {history['valid_metrics'][-1]:.2%}")

        if val_metric > best_val_metric:
            best_val_metric = val_metric
            counter = 0
            torch.save(model.state_dict(), save_path)
        else:
            counter += 1
            if counter >= early_stopping_patience:
                print(f"Early stopping at epoch {epoch + 1}")
                break

    return history


def main():
    set_seed(42)
    path = kagglehub.dataset_download("mateuszbuda/lgg-mri-segmentation")
    data_dir = os.path.join(path, "kaggle_3m")

    images = glob(os.path.join(data_dir, "*", "*[0-9].tif"))
    masks = [img.replace(".tif", "_mask.tif") for img in images]

    train_images, val_test_images, train_masks, val_test_masks = train_test_split(
        images, masks, test_size=0.2, random_state=42
    )
    val_images, test_images, val_masks, test_masks = train_test_split(
        val_test_images, val_test_masks, test_size=0.5, random_state=42
    )

    train_dataset = BrainTumorDataset(train_images, train_masks, transform=get_train_transform())
    val_dataset = BrainTumorDataset(val_images, val_masks, transform=get_val_test_transform())

    weights = [3.0 if cv2.imread(m, cv2.IMREAD_GRAYSCALE).sum() > 0 else 1.0 for m in train_masks]
    sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)

    train_loader = DataLoader(train_dataset, batch_size=16, sampler=sampler)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

    model = smp.UnetPlusPlus(
        encoder_name="resnet50",
        encoder_weights="imagenet",
        in_channels=3,
        classes=1,
    ).to(device)

    dice_loss = smp.losses.DiceLoss(mode="binary")
    focal_loss = smp.losses.FocalLoss(mode="binary")

    def loss_fn(pred, target):
        return 0.7 * dice_loss(pred, target) + 0.3 * focal_loss(pred, target)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    metric = torchmetrics.classification.BinaryF1Score().to(device)

    train(model, optimizer, loss_fn, metric, train_loader, val_loader, n_epochs=50)


if __name__ == "__main__":
    main()