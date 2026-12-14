import segmentation_models_pytorch as smp
import torch
import torchmetrics

from config import (
    CHECKPOINT_PATH,
    ENCODER,
    EPOCHS,
    LR,
    MODEL_PATH,
    PATIENCE,
    SEED,
    WEIGHT_DECAY,
)
from data import make_loaders

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def evaluate_tm(model, data_loader, metric):
    model.eval()
    metric.reset()
    with torch.no_grad():
        for X_batch, y_batch in data_loader:
            y_pred = torch.sigmoid(model(X_batch.to(device)))
            metric.update(y_pred, y_batch.to(device).long())
    return metric.compute().item()


def train(model, optimizer, loss_fn, metric, train_loader, valid_loader, n_epochs):
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", patience=2, factor=0.5
    )
    history = {"train_losses": [], "train_metrics": [], "valid_metrics": []}
    best_val_metric = 0.0
    counter = 0
    start_epoch = 0

    if CHECKPOINT_PATH.exists():
        checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        history = checkpoint["history"]
        best_val_metric = checkpoint["best_val_metric"]
        counter = checkpoint["counter"]
        start_epoch = checkpoint["epoch"] + 1
        print(f"Resuming from epoch {start_epoch + 1}")

    for epoch in range(start_epoch, n_epochs):
        if counter >= PATIENCE:
            print(f"Early stopping at epoch {epoch}")
            break

        total_loss = 0.0
        metric.reset()
        model.train()

        for index, (X_batch, y_batch) in enumerate(train_loader):
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            y_pred = model(X_batch)
            loss = loss_fn(y_pred, y_batch)
            total_loss += loss.item()
            loss.backward()
            optimizer.step()

            metric.update(torch.sigmoid(y_pred), y_batch.long())
            train_metric = metric.compute().item()
            print(f"\rBatch {index + 1}/{len(train_loader)}, "
                  f"loss={total_loss / (index + 1):.4f}, "
                  f"train_metric={train_metric:.2%}", end="")

        history["train_losses"].append(total_loss / len(train_loader))
        history["train_metrics"].append(train_metric)

        val_metric = evaluate_tm(model, valid_loader, metric)
        history["valid_metrics"].append(val_metric)
        scheduler.step(val_metric)

        print(f"\nEpoch {epoch + 1}/{n_epochs}, "
              f"train loss: {history['train_losses'][-1]:.4f}, "
              f"train metric: {train_metric:.2%}, "
              f"valid metric: {val_metric:.2%}")

        if val_metric > best_val_metric:
            best_val_metric = val_metric
            counter = 0
            torch.save(model.state_dict(), MODEL_PATH)
        else:
            counter += 1

        temp_path = CHECKPOINT_PATH.with_suffix(".tmp")
        torch.save({
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "history": history,
            "best_val_metric": best_val_metric,
            "counter": counter,
        }, temp_path)
        temp_path.replace(CHECKPOINT_PATH)

    return history


def main():
    torch.manual_seed(SEED)
    train_loader, val_loader, test_loader = make_loaders()

    model = smp.UnetPlusPlus(
        encoder_name=ENCODER,
        encoder_weights="imagenet",
        in_channels=3,
        classes=1,
    ).to(device)

    dice_loss = smp.losses.DiceLoss(mode="binary")
    focal_loss = smp.losses.FocalLoss(mode="binary")

    def loss_fn(preds, targets):
        return 0.7 * dice_loss(preds, targets) + 0.3 * focal_loss(preds, targets)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    metric = torchmetrics.classification.BinaryF1Score().to(device)

    train(model, optimizer, loss_fn, metric, train_loader, val_loader, n_epochs=EPOCHS)

    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    print(f"test_dice={evaluate_tm(model, test_loader, metric):.2%}")


if __name__ == "__main__":
    main()
