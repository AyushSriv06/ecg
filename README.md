# ECGTransForm

An end-to-end implementation of the architecture proposed in the paper:
> *"ECGTransform: Empowering adaptive ECG arrhythmia classification framework with bidirectional transformer"*

## Architecture Overview
The model classifies ECG physiological signals into 5 arrhythmia subtypes (N, S, V, F, Q) by extracting features through parallel CNN branches and capturing bidirectional temporal context via a Transformer encoder.

The architecture comprises:
- **Multi-scale Convolutional Module**: Three parallel `Conv1d` layers with kernel sizes 5, 9, and 11 to capture varied receptive fields natively.
- **Channel Recalibration Module (CRM)**: An SE (Squeeze-and-Excitation) style attention mechanism to reweight the significance of CNN feature maps.
- **BiDirectional Transformer**: Fuses both forward and reversed temporal dimensions of the processed sequences.
- **Context-Aware Loss**: A weighted Cross Entropy approach to mitigate standard MIT-BIH class imbalance biases.

## File Structure
- `config.py`: Centralized hyperparameters for the architecture and training loop.
- `model.py`: The full `ECGTransForm` PyTorch architecture implementation.
- `data_preprocessing.py`: Standalone script to download the raw PhysioNet MIT-BIH database using `wfdb`, calculate R-peak windows (`0.8s`), map labels to AAMI standard superclasses, and dynamically resample to a constant 187 length.
- `losses.py`: Implementation of the paper's specific `ContextAwareLoss`.
- `train.py`: PyTorch training pipeline, metrics logger, and checkpoint saver.
- `evaluate.py`: Performance computation (Macro F1, Specificity, Confusion Matrices).
- `ECGTransForm_Training.ipynb`: A standalone, plug-and-play **Google Colab Notebook**.

## Training on Google Colab 🚀
The absolute easiest way to run this architecture is via Google Colab. 

1. Upload `ECGTransForm_Training.ipynb` to your Colab Workspace.
2. Under **Runtime > Change runtime type**, select **T4 GPU** (or A100 if available).
3. Select **Runtime > Run All**.
4. The notebook will automatically download the raw MIT-BIH `.dat` signal files from PhysioNet, parse the `.atr` annotations, establish the class distributions, and train for 60 Epochs.
