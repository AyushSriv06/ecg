"""
Evaluation utilities for ECGTransForm.

Computes accuracy, precision, recall, F1, specificity,
and generates confusion matrix visualization.
"""

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)


@torch.no_grad()
def get_predictions(model, loader, device):
    """Run model on all batches and collect predictions & labels."""
    model.eval()
    all_preds = []
    all_labels = []

    for signals, labels in loader:
        signals = signals.to(device, non_blocking=True)
        logits = model(signals)
        preds = logits.argmax(dim=1).cpu().numpy()
        all_preds.append(preds)
        all_labels.append(labels.numpy())

    return np.concatenate(all_preds), np.concatenate(all_labels)


def compute_specificity(y_true, y_pred, num_classes):
    """Compute per-class specificity from confusion matrix."""
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    specificity = []
    for i in range(num_classes):
        tn = cm.sum() - cm[i, :].sum() - cm[:, i].sum() + cm[i, i]
        fp = cm[:, i].sum() - cm[i, i]
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        specificity.append(spec)
    return specificity


def evaluate_model(model, test_loader, device, class_names=None):
    """
    Full evaluation: accuracy, precision, recall, F1, specificity,
    classification report, and confusion matrix.
    """
    y_pred, y_true = get_predictions(model, test_loader, device)

    num_classes = len(np.unique(y_true))
    if class_names is None:
        class_names = [str(i) for i in range(num_classes)]

    # Overall metrics
    acc = accuracy_score(y_true, y_pred)
    prec_macro = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec_macro = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    print(f"\n{'='*60}")
    print("TEST SET EVALUATION")
    print(f"{'='*60}")
    print(f"Overall Accuracy:     {acc * 100:.2f}%")
    print(f"Macro Precision:      {prec_macro * 100:.2f}%")
    print(f"Macro Recall:         {rec_macro * 100:.2f}%")
    print(f"Macro F1:             {f1_macro * 100:.2f}%")
    print(f"Weighted F1:          {f1_weighted * 100:.2f}%")

    # Per-class specificity
    specificity = compute_specificity(y_true, y_pred, num_classes)
    print(f"\nPer-class Specificity:")
    for name, spec in zip(class_names, specificity):
        print(f"  {name}: {spec * 100:.2f}%")

    # Classification report
    print(f"\n{'-'*60}")
    print("Classification Report:")
    print(classification_report(y_true, y_pred, target_names=class_names,
                                zero_division=0))

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    print(f"Confusion Matrix:")
    print(cm)

    # Try to plot if matplotlib/seaborn are available
    try:
        plot_confusion_matrix(cm, class_names)
    except ImportError:
        print("(Install matplotlib and seaborn for confusion matrix plot)")

    return {
        "accuracy": acc,
        "precision_macro": prec_macro,
        "recall_macro": rec_macro,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
        "specificity": specificity,
        "confusion_matrix": cm,
    }


def plot_confusion_matrix(cm, class_names, save_path="confusion_matrix.png"):
    """Plot and save confusion matrix heatmap."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual", fontsize=12)
    ax.set_title("Confusion Matrix — ECGTransForm", fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f"Confusion matrix saved to {save_path}")
