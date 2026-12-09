"""Reusable PyTorch training loops for the model catalogue.

Expected batches:
- classification: (images, class_ids)
- segmentation: (images, masks), masks are integer class maps (B,H,W) or
  (B,D,H,W), unless binary_mode=True.
- torchvision detection: (list[image_tensor], list[target_dict])
"""
from __future__ import annotations
from pathlib import Path
import torch
from torch import nn


def _unwrap_logits(output):
    if isinstance(output, dict):
        if "out" in output:
            return output["out"]
        raise ValueError("Model returned a dict without an 'out' tensor.")
    return output


def train_classifier(model, train_loader, optimizer, device, epochs,
                     val_loader=None, criterion=None, save_path="best_classifier.pt"):
    criterion = criterion or nn.CrossEntropyLoss()
    model.to(device)
    best = float("inf")
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total, correct, count = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device).long()
            optimizer.zero_grad(set_to_none=True)
            logits = _unwrap_logits(model(images))
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total += loss.item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            count += labels.size(0)
        record = {"epoch": epoch, "train_loss": total / max(count, 1),
                  "train_accuracy": correct / max(count, 1)}
        if val_loader is not None:
            val_loss, val_acc = evaluate_classifier(model, val_loader, device, criterion)
            record.update(val_loss=val_loss, val_accuracy=val_acc)
            if val_loss < best:
                best = val_loss
                torch.save(model.state_dict(), save_path)
        history.append(record)
        print(record)
    return history


@torch.no_grad()
def evaluate_classifier(model, loader, device, criterion=None):
    criterion = criterion or nn.CrossEntropyLoss()
    model.eval()
    total, correct, count = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device).long()
        logits = _unwrap_logits(model(images))
        total += criterion(logits, labels).item() * labels.size(0)
        correct += (logits.argmax(1) == labels).sum().item()
        count += labels.size(0)
    return total / max(count, 1), correct / max(count, 1)


def train_segmenter(model, train_loader, optimizer, device, epochs,
                    val_loader=None, binary_mode=False, save_path="best_segmenter.pt"):
    """Train a 2D/3D segmentation model using BCE (binary) or CE (multi-class)."""
    model.to(device)
    criterion = nn.BCEWithLogitsLoss() if binary_mode else nn.CrossEntropyLoss()
    best = float("inf")
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total, count = 0.0, 0
        for images, masks in train_loader:
            images = images.to(device)
            masks = masks.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = _unwrap_logits(model(images))
            if binary_mode:
                if masks.ndim == logits.ndim - 1:
                    masks = masks.unsqueeze(1)
                loss = criterion(logits, masks.float())
            else:
                if masks.ndim == logits.ndim and masks.shape[1] == 1:
                    masks = masks[:, 0]
                loss = criterion(logits, masks.long())
            loss.backward()
            optimizer.step()
            batch = images.size(0)
            total += loss.item() * batch
            count += batch
        record = {"epoch": epoch, "train_loss": total / max(count, 1)}
        if val_loader is not None:
            val_loss = evaluate_segmenter(model, val_loader, device, binary_mode)
            record["val_loss"] = val_loss
            if val_loss < best:
                best = val_loss
                torch.save(model.state_dict(), save_path)
        history.append(record)
        print(record)
    return history


@torch.no_grad()
def evaluate_segmenter(model, loader, device, binary_mode=False):
    criterion = nn.BCEWithLogitsLoss() if binary_mode else nn.CrossEntropyLoss()
    model.eval()
    total, count = 0.0, 0
    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)
        logits = _unwrap_logits(model(images))
        if binary_mode:
            if masks.ndim == logits.ndim - 1:
                masks = masks.unsqueeze(1)
            loss = criterion(logits, masks.float())
        else:
            if masks.ndim == logits.ndim and masks.shape[1] == 1:
                masks = masks[:, 0]
            loss = criterion(logits, masks.long())
        total += loss.item() * images.size(0)
        count += images.size(0)
    return total / max(count, 1)


def train_torchvision_detector(model, train_loader, optimizer, device, epochs,
                               save_path="best_detector.pt"):
    """Train torchvision detection models; each target needs boxes and labels."""
    model.to(device)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        running, batches = 0.0, 0
        for images, targets in train_loader:
            images = [image.to(device) for image in images]
            targets = [{k: v.to(device) for k, v in target.items()}
                       for target in targets]
            optimizer.zero_grad(set_to_none=True)
            losses = model(images, targets)
            loss = sum(losses.values())
            loss.backward()
            optimizer.step()
            running += loss.item()
            batches += 1
        record = {"epoch": epoch, "train_loss": running / max(batches, 1)}
        history.append(record)
        print(record)
        torch.save(model.state_dict(), save_path)
    return history
