"""
Configuration for ECGTransForm model.
All hyperparameters from the paper in one place.
"""


class Config:
    # ── Data ──────────────────────────────────────────────
    input_length = 187          # heartbeat length (zero-padded)
    in_channels = 1             # single-lead ECG

    # ── Multi-scale CNN ───────────────────────────────────
    ms_kernels = [5, 9, 11]     # Block 1 parallel kernel sizes
    ms_filters = 32             # Block 1 number of filters
    block2_filters = 64         # Block 2 number of filters
    block2_kernel = 8
    block3_filters = 128        # Block 3 number of filters
    block3_kernel = 8
    pool_size = 2
    pool_stride = 2

    # ── Channel Recalibration Module ──────────────────────
    crm_reduction = 8           # squeeze ratio  (128 → 128//8 = 16→ back to 128)
    # NOTE: paper says 128→8→128 explicitly, so we use reduction_channels=8

    # ── Bidirectional Transformer ─────────────────────────
    embed_dim = 128             # d_model
    num_heads = 5
    num_layers = 3
    dim_feedforward = 512
    transformer_dropout = 0.5

    # ── Training ──────────────────────────────────────────
    batch_size = 128
    epochs = 60
    learning_rate = 1e-3
    weight_decay = 1e-4
    mu = 1.0                    # CAL weight parameter

    # ── Dataset ───────────────────────────────────────────
    # MIT-BIH: 5 classes  (N, S, V, F, Q)
    # PTB:     2 classes  (Normal, Myocardial Infarction)
    num_classes_mitbih = 5
    num_classes_ptb = 2

    # ── Paths (update for Colab) ──────────────────────────
    mitbih_train_path = "data/mitbih_train.csv"
    mitbih_test_path = "data/mitbih_test.csv"
    ptb_normal_path = "data/ptbdb_normal.csv"
    ptb_abnormal_path = "data/ptbdb_abnormal.csv"
    checkpoint_dir = "checkpoints"
