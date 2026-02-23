"""
Training script: fine-tune MobileNet/ResNet on eye open/closed (and optionally yawn) data.
Saves best checkpoint by validation accuracy to models/.
"""

import argparse
import os
import sys

import torch
import torch.nn as nn
from tqdm import tqdm

# Add project root for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.dataset import get_dataloaders, DEFAULT_INPUT_SIZE
from src.model import get_model


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    for images, labels in tqdm(loader, desc="Train", leave=False):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        pred = logits.argmax(dim=1)
        correct += (pred == labels).sum().item()
        total += labels.size(0)
    return total_loss / len(loader), correct / total if total else 0.0


@torch.no_grad()
def eval_epoch(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        loss = criterion(logits, labels)
        total_loss += loss.item()
        pred = logits.argmax(dim=1)
        correct += (pred == labels).sum().item()
        total += labels.size(0)
    return total_loss / len(loader) if len(loader) else 0.0, correct / total if total else 0.0


def main():
    parser = argparse.ArgumentParser(description="Train eye state classifier")
    parser.add_argument("--data", type=str, default="data/eye_dataset", help="Path to dataset root")
    parser.add_argument("--model", type=str, default="mobilenet_v2", choices=["mobilenet_v2", "resnet18"])
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--output", type=str, default="models/best.pt", help="Checkpoint path")
    parser.add_argument("--input_size", type=int, default=DEFAULT_INPUT_SIZE)
    parser.add_argument("--freeze_backbone_epochs", type=int, default=1, help="Train only head for this many epochs")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(os.path.dirname(args.output) or "models", exist_ok=True)

    train_loader, val_loader, classes = get_dataloaders(
        args.data,
        batch_size=args.batch_size,
        input_size=args.input_size,
        num_workers=0,
    )
    num_classes = len(classes)

    # Use certifi CA bundle for HTTPS (fixes SSL verification on macOS when Python lacks system certs)
    try:
        import certifi
        os.environ["SSL_CERT_FILE"] = certifi.where()
    except ImportError:
        pass

    model = get_model(model_name=args.model, num_classes=num_classes, pretrained=True)
    model = model.to(device)

    # Optionally freeze backbone and train only head
    if args.freeze_backbone_epochs > 0:
        for name, param in model.named_parameters():
            if "classifier" not in name and "fc" not in name:
                param.requires_grad = False

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)
    best_acc = 0.0

    for epoch in range(args.epochs):
        if epoch == args.freeze_backbone_epochs:
            for param in model.parameters():
                param.requires_grad = True
            optimizer = torch.optim.Adam(model.parameters(), lr=args.lr * 0.1)

        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = eval_epoch(model, val_loader, criterion, device)
        print(f"Epoch {epoch + 1}/{args.epochs}  train_loss={train_loss:.4f} train_acc={train_acc:.4f}  val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({
                "state_dict": model.state_dict(),
                "model_name": args.model,
                "num_classes": num_classes,
                "classes": classes,
            }, args.output)
            print(f"  -> Saved best to {args.output}")

    print(f"Done. Best val accuracy: {best_acc:.4f}")


if __name__ == "__main__":
    main()
