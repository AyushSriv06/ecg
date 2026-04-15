"""
Raw Data preprocessing for ECGTransForm.

Downloads RAW MIT-BIH Arrhythmia Database from PhysioNet,
extracts R-peak segmented beats, maps them to the 5 AAMI classes,
and generates PyTorch DataLoaders.
"""

import os
import wfdb
import numpy as np
import torch
from scipy.signal import resample
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split


AAMI_MAPPING = {
    'N': 0, 'L': 0, 'R': 0, 'e': 0, 'j': 0,
    'A': 1, 'a': 1, 'J': 1, 'S': 1,
    'V': 2, 'E': 2,
    'F': 3,
    '/': 4, 'f': 4, 'Q': 4
}

class ECGDataset(Dataset):
    def __init__(self, signals: np.ndarray, labels: np.ndarray):
        self.signals = torch.tensor(signals, dtype=torch.float32).unsqueeze(1)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return self.signals[idx], self.labels[idx]

def fetch_and_process_raw_mitbih(output_length=187, window_hz=360, data_dir='data/mitdb'):
    """
    Downloads raw MIT-BIH dataset from PhysioNet and slices windows around R-peaks.
    Returns: X (signals), y (labels)
    """
    if not os.path.exists(data_dir):
        print(f"Downloading Raw MIT-BIH to {data_dir}...")
        os.makedirs(data_dir, exist_ok=True)
        wfdb.dl_database('mitdb', data_dir)
    
    records = [f.split('.')[0] for f in os.listdir(data_dir) if f.endswith('.dat')]
    records.sort()
    
    signals_list = []
    labels_list = []
    
    # Extracted window: 0.3s before to 0.5s after peak at 360Hz.
    left_offset = int(0.3 * window_hz)
    right_offset = int(0.5 * window_hz)
    
    print(f"Extracting heartbeats from {len(records)} records...")
    for r in records:
        record_path = os.path.join(data_dir, r)
        try:
            record = wfdb.rdrecord(record_path)
            annotation = wfdb.rdann(record_path, 'atr')
            
            sig = record.p_signal[:, 0]
            symbols = annotation.symbol
            peaks = annotation.sample
            
            for symbol, peak in zip(symbols, peaks):
                if symbol in AAMI_MAPPING:
                    start = peak - left_offset
                    end = peak + right_offset
                    
                    if start >= 0 and end < len(sig):
                        beat = sig[start:end]
                        # Resample down to consistent vector length
                        beat_resampled = resample(beat, output_length)
                        
                        # Min-Max Normalization to [0, 1]
                        b_min, b_max = beat_resampled.min(), beat_resampled.max()
                        beat_norm = (beat_resampled - b_min) / (b_max - b_min) if b_max > b_min else beat_resampled
                            
                        signals_list.append(beat_norm)
                        labels_list.append(AAMI_MAPPING[symbol])
                        
        except Exception as e:
            print(f"Error processing record {r}: {e}")
            
    X = np.array(signals_list, dtype=np.float32)
    y = np.array(labels_list, dtype=np.int64)
    return X, y

def load_mitbih_raw(output_length=187, batch_size=128):
    """Orchestrates fetching, splitting, and dataloader creation."""
    X_all, y_all = fetch_and_process_raw_mitbih(output_length=output_length)
    
    X_train, X_temp, y_train, y_temp = train_test_split(
        X_all, y_all, test_size=0.20, random_state=42, stratify=y_all
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )
    
    return X_train, y_train, X_val, y_val, X_test, y_test

def create_dataloaders(X_train, y_train, X_val, y_val, X_test, y_test, batch_size=128):
    train_loader = DataLoader(ECGDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(ECGDataset(X_val, y_val), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(ECGDataset(X_test, y_test), batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader

if __name__ == "__main__":
    X_tr, y_tr, X_v, y_v, X_te, y_te = load_mitbih_raw()
    print(f"Train/Val/Test instances: {len(y_tr)} / {len(y_v)} / {len(y_te)}")
