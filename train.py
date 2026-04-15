"""
Training script for ECGTransForm.

Usage:
    python train.py --dataset mitbih
    python train.py --dataset ptb
"""

import argparse
import os
import time
import numpy as np
import torch
import torch.nn as nn

from config import Config
from model import ECGTransForm
from losses import compute_cal_weights, ContextAwareLoss
from data_preprocessing import load_mitbih, load_ptb, create_dataloaders
from evaluate import evaluate_model
from utils import set_seed, get_device, save_checkpoint, AverageMeter


def train_one_epoch(model, loader, criterion, optimizer, device):
    """Train for one epoch, return average loss and accuracy."""
    model.train()
    loss_meter = AverageMeter()
    correct = 0
    total = 0

    for signals, labels in loader:
        signals = signals.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        logits = model(signals)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        loss_meter.update(loss.item(), signals.size(0))
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    accuracy = correct / total * 100
    return loss_meter.avg, accuracy


@torch.no_grad()
def validate(model, loader, criterion, device):
    """Validate, return average loss and accuracy."""
    model.eval()
    loss_meter = AverageMeter()
    correct = 0
    total = 0

    for signals, labels in loader:
        signals = signals.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(signals)
        loss = criterion(logits, labels)

        loss_meter.update(loss.item(), signals.size(0))
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    accuracy = correct / total * 100
    return loss_meter.avg, accuracy


def main(args):
    set_seed(42)
    device = get_device()
    print(f"Device: {device}")

    # ── Load Data ─────────────────────────────────────────
    if args.dataset == "mitbih":
        num_classes = Config.num_classes_mitbih
        X_train, y_train, X_val, y_val, X_test, y_test = load_mitbih(
            Config.mitbih_train_path, Config.mitbih_test_path
        )
    elif args.dataset == "ptb":
        num_classes = Config.num_classes_ptb
        X_train, y_train, X_val, y_val, X_test, y_test = load_ptb(
            Config.ptb_normal_path, Config.ptb_abnormal_path
        )
    else:
        raise ValueError(f"Unknown dataset: {args.dataset}")

    print(f"Dataset: {args.dataset}")
    print(f"Train: {len(y_train)} | Val: {len(y_val)} | Test: {len(y_test)}")
    print(f"Classes: {num_classes}")

    # Class distribution
    classes, counts = np.unique(y_train, return_counts=True)
    for cls, cnt in zip(classes, counts):
        print(f"  Class {int(cls)}: {cnt} ({cnt / len(y_train) * 100:.1f}%)")

    train_loader, val_loader, test_loader = create_dataloaders(
        X_train, y_train, X_val, y_val, X_test, y_test,
        batch_size=Config.batch_size
    )

    # ── Model ─────────────────────────────────────────────
    model = ECGTransForm(
        num_classes=num_classes,
        in_channels=Config.in_channels,
        ms_filters=Config.ms_filters,
        ms_kernels=Config.ms_kernels,
        block2_filters=Config.block2_filters,
        block3_filters=Config.block3_filters,
        block2_kernel=Config.block2_kernel,
        block3_kernel=Config.block3_kernel,
        crm_reduction=Config.crm_reduction,
        embed_dim=Config.embed_dim,
        num_heads=Config.num_heads,
        num_layers=Config.num_layers,
        dim_feedforward=Config.dim_feedforward,
        dropout=Config.transformer_dropout,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")

    # ── Loss & Optimizer ──────────────────────────────────
    cal_weights = compute_cal_weights(y_train, mu=Config.mu).to(device)
    print(f"CAL weights: {cal_weights}")
    criterion = ContextAwareLoss(cal_weights).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=Config.learning_rate,
        weight_decay=Config.weight_decay,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=5, verbose=True
    )

    # ── Training Loop ─────────────────────────────────────
    best_val_acc = 0.0
    checkpoint_path = os.path.join(
        Config.checkpoint_dir, f"ecgtransform_{args.dataset}_best.pth"
    )

    print(f"\n{'='*60}")
    print(f"Training ECGTransForm on {args.dataset.upper()} for {Config.epochs} epochs")
    print(f"{'='*60}\n")

    for epoch in range(1, Config.epochs + 1):
        t0 = time.time()

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_acc = validate(model, val_loader, criterion, device)

        scheduler.step(val_acc)
        elapsed = time.time() - t0

        # Logging
        print(
            f"Epoch [{epoch:3d}/{Config.epochs}] "
            f"Train Loss: {train_loss:.4f}  Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f}  Acc: {val_acc:.2f}% | "
            f"Time: {elapsed:.1f}s"
        )

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(model, optimizer, epoch, val_acc, checkpoint_path)
            print(f"  ✓ New best model saved (val_acc={val_acc:.2f}%)")

    print(f"\n{'='*60}")
    print(f"Best validation accuracy: {best_val_acc:.2f}%")
    print(f"{'='*60}\n")

    # ── Final Evaluation on Test Set ──────────────────────
    print("Loading best model for final test evaluation...")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    if args.dataset == "mitbih":
        class_names = ["N", "S", "V", "F", "Q"]
    else:
        class_names = ["Normal", "MI"]

    evaluate_model(model, test_loader, device, class_names=class_names)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ECGTransForm")
    parser.add_argument(
        "--dataset", type=str, default="mitbih",
        choices=["mitbih", "ptb"],
        help="Dataset to train on: mitbih or ptb"
    )
    args = parser.parse_args()
    main(args)
