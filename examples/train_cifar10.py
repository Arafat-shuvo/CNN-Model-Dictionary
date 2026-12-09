"""Small CIFAR-10 training example using the VGG implementation."""

import argparse
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

from models.classification import VGG


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform = transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2470, 0.2435, 0.2616)),
    ])
    train_set = datasets.CIFAR10("./data", train=True, download=True,
                                 transform=transform)
    loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                        num_workers=2, pin_memory=device.type == "cuda")

    model = VGG("VGG11", num_classes=10).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        correct = 0
        seen = 0
        progress = tqdm(loader, desc=f"Epoch {epoch + 1}/{args.epochs}")
        for images, labels in progress:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            seen += labels.size(0)
            progress.set_postfix(loss=f"{loss.item():.4f}")
        print(f"epoch={epoch + 1} loss={total_loss / seen:.4f} "
              f"accuracy={correct / seen:.4f}")

    torch.save(model.state_dict(), "vgg11_cifar10.pth")
    print(f"Saved weights to vgg11_cifar10.pth on {device}.")


if __name__ == "__main__":
    main()
