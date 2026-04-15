"""
ECGTransForm: Bidirectional Transformer for ECG Arrhythmia Classification.

Architecture:
    Multi-scale CNN → Channel Recalibration → Bidirectional Transformer → Classifier
"""

import math
import torch
import torch.nn as nn


# ──────────────────────────────────────────────────────────────────────────────
# Positional Encoding
# ──────────────────────────────────────────────────────────────────────────────
class PositionalEncoding(nn.Module):
    """Learnable positional encoding added to transformer input."""

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)                       # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, seq_len, d_model)"""
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


# ──────────────────────────────────────────────────────────────────────────────
# Multi-Scale Convolutional Block 1
# ──────────────────────────────────────────────────────────────────────────────
class MultiScaleConvBlock(nn.Module):
    """
    Three parallel Conv1d branches with kernels 5, 9, 11 (32 filters each).
    Outputs are element-wise averaged, then BN → ReLU → MaxPool.
    """

    def __init__(self, in_channels: int = 1, out_channels: int = 32,
                 kernels: list = None):
        super().__init__()
        if kernels is None:
            kernels = [5, 9, 11]

        self.branches = nn.ModuleList([
            nn.Conv1d(in_channels, out_channels, kernel_size=k,
                      padding=k // 2)                       # "same" padding
            for k in kernels
        ])
        self.bn = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        branch_outs = [branch(x) for branch in self.branches]
        # Element-wise average (Formula 1 in paper)
        out = torch.stack(branch_outs, dim=0).mean(dim=0)
        out = self.pool(self.relu(self.bn(out)))
        return out


# ──────────────────────────────────────────────────────────────────────────────
# Standard Conv Block (Blocks 2 & 3)
# ──────────────────────────────────────────────────────────────────────────────
class ConvBlock(nn.Module):
    """Conv1d → BatchNorm → ReLU → MaxPool."""

    def __init__(self, in_channels: int, out_channels: int,
                 kernel_size: int = 8):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size,
                              padding=kernel_size // 2)
        self.bn = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.relu(self.bn(self.conv(x))))


# ──────────────────────────────────────────────────────────────────────────────
# Channel Recalibration Module  (Squeeze-and-Excitation variant)
# ──────────────────────────────────────────────────────────────────────────────
class ChannelRecalibrationModule(nn.Module):
    """
    SE-style block:
        GAP → Linear(C, r) → ReLU → Linear(r, C) → Sigmoid → scale
    Paper specifies:  128 → 8 → 128
    """

    def __init__(self, channels: int = 128, reduction_channels: int = 8):
        super().__init__()
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, reduction_channels),
            nn.ReLU(inplace=True),
            nn.Linear(reduction_channels, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, channels, seq_len)"""
        batch, channels, _ = x.size()
        # Squeeze
        scale = self.gap(x).view(batch, channels)       # (B, C)
        # Excitation
        scale = self.fc(scale).view(batch, channels, 1)  # (B, C, 1)
        # Scale
        return x * scale


# ──────────────────────────────────────────────────────────────────────────────
# Bidirectional Transformer Encoder
# ──────────────────────────────────────────────────────────────────────────────
class BiDirectionalTransformer(nn.Module):
    """
    Two parallel TransformerEncoders:
        - Forward encoder:  processes sequence left-to-right
        - Backward encoder: processes time-reversed sequence
    Outputs concatenated → Linear(2C, C) fusion.
    """

    def __init__(self, d_model: int = 128, nhead: int = 5,
                 num_layers: int = 3, dim_feedforward: int = 512,
                 dropout: float = 0.5):
        super().__init__()
        self.pos_enc = PositionalEncoding(d_model, dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.forward_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers
        )
        # Separate encoder for backward direction
        encoder_layer_bw = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.backward_encoder = nn.TransformerEncoder(
            encoder_layer_bw, num_layers=num_layers
        )
        # Fusion layer  W_O: (2*d_model) → d_model
        self.fusion = nn.Linear(2 * d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, seq_len, d_model)
        Returns: (batch, seq_len, d_model)
        """
        # Forward path
        x_fwd = self.pos_enc(x)
        h_fwd = self.forward_encoder(x_fwd)              # (B, T, D)

        # Backward path  (reverse along time axis)
        x_bwd = torch.flip(x, dims=[1])
        x_bwd = self.pos_enc(x_bwd)
        h_bwd = self.backward_encoder(x_bwd)
        h_bwd = torch.flip(h_bwd, dims=[1])              # flip back to align

        # Concatenate & fuse
        h_cat = torch.cat([h_fwd, h_bwd], dim=-1)        # (B, T, 2D)
        out = self.fusion(h_cat)                           # (B, T, D)
        return out


# ──────────────────────────────────────────────────────────────────────────────
# Full ECGTransForm Model
# ──────────────────────────────────────────────────────────────────────────────
class ECGTransForm(nn.Module):
    """
    ECGTransForm end-to-end model.

    Input:  (batch, 1, 187)   — single-lead ECG heartbeat
    Output: (batch, num_classes)
    """

    def __init__(self, num_classes: int = 5,
                 in_channels: int = 1,
                 ms_filters: int = 32,
                 ms_kernels: list = None,
                 block2_filters: int = 64,
                 block3_filters: int = 128,
                 block2_kernel: int = 8,
                 block3_kernel: int = 8,
                 crm_reduction: int = 8,
                 embed_dim: int = 128,
                 num_heads: int = 5,
                 num_layers: int = 3,
                 dim_feedforward: int = 512,
                 dropout: float = 0.5):
        super().__init__()
        if ms_kernels is None:
            ms_kernels = [5, 9, 11]

        # ── CNN Backbone ──────────────────────────────────
        self.block1 = MultiScaleConvBlock(in_channels, ms_filters, ms_kernels)
        self.block2 = ConvBlock(ms_filters, block2_filters, block2_kernel)
        self.block3 = ConvBlock(block2_filters, block3_filters, block3_kernel)

        # ── Channel Recalibration ─────────────────────────
        self.crm = ChannelRecalibrationModule(block3_filters, crm_reduction)

        # ── Bidirectional Transformer ─────────────────────
        self.bitrans = BiDirectionalTransformer(
            d_model=embed_dim,
            nhead=num_heads,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
        )

        # ── Classifier ───────────────────────────────────
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, 1, 187)
        """
        # CNN feature extraction
        x = self.block1(x)          # (B, 32, 93)
        x = self.block2(x)          # (B, 64, 46)
        x = self.block3(x)          # (B, 128, 23)

        # Channel recalibration
        x = self.crm(x)             # (B, 128, 23)

        # Reshape for transformer: (B, C, T) → (B, T, C)
        x = x.permute(0, 2, 1)      # (B, 23, 128)

        # Bidirectional transformer
        x = self.bitrans(x)          # (B, 23, 128)

        # Global average pooling over time
        x = x.mean(dim=1)            # (B, 128)

        # Classification
        out = self.classifier(x)     # (B, num_classes)
        return out


# ──────────────────────────────────────────────────────────────────────────────
# Quick sanity check
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    model = ECGTransForm(num_classes=5)
    dummy = torch.randn(4, 1, 187)
    logits = model(dummy)
    print(f"Input shape:  {dummy.shape}")
    print(f"Output shape: {logits.shape}")
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total params: {total_params:,}")
