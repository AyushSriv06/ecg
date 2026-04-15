"""
Context-Aware Loss (CAL) for ECG arrhythmia classification.

Addresses extreme class imbalance in ECG datasets by computing
per-class weights:  w_i = max(1, log(μ · N / n_i))
"""

import math
import torch
import torch.nn as nn
import numpy as np


def compute_cal_weights(labels: np.ndarray, mu: float = 1.0) -> torch.Tensor:
    """
    Compute Context-Aware Loss weights from training labels.

    Args:
        labels: 1-D array of integer class labels.
        mu:     scaling factor (default 1.0 per paper).

    Returns:
        Tensor of shape (num_classes,) with per-class weights.
    """
    classes, counts = np.unique(labels, return_counts=True)
    num_classes = len(classes)
    total = len(labels)

    weights = np.zeros(num_classes, dtype=np.float32)
    for i, count in enumerate(counts):
        weights[i] = max(1.0, math.log(mu * total / count))

    return torch.tensor(weights, dtype=torch.float32)


class ContextAwareLoss(nn.Module):
    """
    Weighted CrossEntropyLoss using Context-Aware weights.

    Usage:
        weights = compute_cal_weights(train_labels, mu=1.0)
        criterion = ContextAwareLoss(weights)
        loss = criterion(logits, targets)
    """

    def __init__(self, class_weights: torch.Tensor):
        super().__init__()
        self.register_buffer("class_weights", class_weights)
        self.ce = nn.CrossEntropyLoss(weight=self.class_weights)

    def forward(self, logits: torch.Tensor,
                targets: torch.Tensor) -> torch.Tensor:
        return self.ce(logits, targets)
