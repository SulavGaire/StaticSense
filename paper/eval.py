import argparse, os, json, ast
import numpy as np
import pandas as pd
from scipy.ndimage import zoom
from scipy.stats import linregress
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# Subcarrier indices for phase sanitization
sub_idx = np.arange(-64, 64)

# ---------------- CSI Processing -----------------
def parse_csi(data_str):
    try:
        buf_list = ast.literal_eval(data_str)
        buf_array = np.array(buf_list, dtype=np.int32)
        if len(buf_array) < 256: return None
        ht_buf = buf_array[-256:]
        csi_imag = ht_buf[0::2][:128]
        csi_real = ht_buf[1::2][:128]
        return csi_real + 1j * csi_imag
    except:
        return None

def hampel(vals_orig, k=7, t0=3):
    vals = np.array(vals_orig)
    n = len(vals)
    new_vals = vals.copy()
    for i in range(k, n-k):
        window = vals[i-k:i+k+1]
        median = np.median(window)
        mad = np.median(np.abs(window - median))
        mad = mad if mad !=0 else 1e-8
        if np.abs(vals[i]-median) > t0*mad:
            new_vals[i] = median
    return new_vals

def sanitize_phase(phase):
    unwrapped = np.unwrap(phase)
    slope, intercept, _, _, _ = linregress(sub_idx, unwrapped)
    sanitized = unwrapped - (slope * sub_idx + intercept)
    return np.angle(np.exp(1j * sanitized))

def load_and_preprocess_csv(csv_path):
    df = pd.read_csv(csv_path, header=None)
    df.columns = ['type','id','mac','rssi','rate','sig_mode','mcs','bandwidth','smoothing','not_sounding',
                  'aggregation','stbc','fec_coding','sgi','noise_floor','ampdu_cnt','channel','secondary_channel',
                  'local_timestamp','ant','sig_len','rx_state','len','first_word','data']
    amplitudes, phases = [], []

    for _, row in df.iterrows():
        if row['type']=='CSI_DATA':
            csi = parse_csi(row['data'])
            if csi is not None:
                amp = np.abs(csi)
                phase = np.angle(csi)
                sanitized_phase = sanitize_phase(phase)
                amplitudes.append(amp)
                phases.append(sanitized_phase)

    if not amplitudes: return None, None
    amps = np.array(amplitudes)
    phases = np.array(phases)
    amps_clean = np.zeros_like(amps)
    for sc in range(amps.shape[1]):
        amps_clean[:,sc] = hampel(amps[:,sc])
    return amps_clean, phases

# ----------- Baseline subtraction ---------------
def subtract_empty_box(object_amps, object_phases, empty_amps, empty_phases):
    empty_mean_amp = np.mean(empty_amps, axis=0)
    residual_amp = np.clip(object_amps - empty_mean_amp, 0, None)
    empty_mean_phase = np.angle(np.mean(np.exp(1j * empty_phases), axis=0))
    residual_phase = np.angle(np.exp(1j * (object_phases - empty_mean_phase)))
    return residual_amp, residual_phase

# ----------- Windowing -------------------------
def extract_windows(amps, phases, window_size=128, stride=64):
    windows = []
    num_time = amps.shape[0]
    for start in range(0, num_time-window_size+1, stride):
        amp_win = amps[start:start+window_size,:]
        phase_win = phases[start:start+window_size,:]
        amp_win = (amp_win - np.min(amp_win)) / (np.max(amp_win) - np.min(amp_win) + 1e-8)
        phase_win = (phase_win + np.pi) / (2 * np.pi)
        amp_resized = zoom(amp_win, (224/window_size, 224/128), order=1)
        phase_resized = zoom(phase_win, (224/window_size, 224/128), order=1)
        window_stack = np.stack([amp_resized, phase_resized], axis=0)
        windows.append(window_stack)
    return windows

# ---------------- Dataset ----------------------
class CSIDataset(Dataset):
    def __init__(self, images, labels):
        self.images = images
        self.labels = labels
    def __len__(self):
        return len(self.labels)
    def __getitem__(self, idx):
        img = torch.from_numpy(self.images[idx]).float()
        label = self.labels[idx]
        return img, label

# ---------------- Evaluation -------------------
def evaluate(args):
    manifest_path = args.dataset_path
    model_path = args.model_path
    manifest_dir = os.path.dirname(manifest_path)

    # Load empty entries
    empty_amps_all, empty_phases_all = [], []
    with open(manifest_path,'r') as f:
        for line in f:
            entry = json.loads(line)
            if entry.get('tag_name')=='empty':
                csv_path = os.path.join(manifest_dir, entry['csi_csv_path'])
                amps, phases = load_and_preprocess_csv(csv_path)
                if amps is not None:
                    empty_amps_all.append(amps)
                    empty_phases_all.append(phases)

    empty_amps = np.concatenate(empty_amps_all, axis=0)
    empty_phases = np.concatenate(empty_phases_all, axis=0)

    # Load objects
    all_windows, all_labels, class_names = [], [], set()
    with open(manifest_path,'r') as f:
        for line in f:
            entry = json.loads(line)
            class_name = entry.get('tag_name','unknown')
            if class_name in ['empty','unknown']: continue
            csv_path = os.path.join(manifest_dir, entry['csi_csv_path'])
            amps_clean, phases = load_and_preprocess_csv(csv_path)
            if amps_clean is not None:
                amps_residual, phases_residual = subtract_empty_box(amps_clean, phases, empty_amps, empty_phases)
                windows = extract_windows(amps_residual, phases_residual)
                all_windows.extend(windows)
                all_labels.extend([class_name]*len(windows))
                class_names.add(class_name)

    class_names = sorted(list(class_names))
    class_map = {name:i for i,name in enumerate(class_names)}
    y_labels = [class_map[label] for label in all_labels]

    dataset = CSIDataset(all_windows, y_labels)
    loader = DataLoader(dataset, batch_size=16, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.resnet18(weights=None)
    model.conv1 = nn.Conv2d(2, 64, kernel_size=7, stride=2, padding=3, bias=False)
    model.fc = nn.Linear(model.fc.in_features, len(class_names))
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    preds, true_labels = [], []
    with torch.no_grad():
        for imgs, lbls in loader:
            imgs = imgs.to(device)
            outputs = model(imgs)
            preds.extend(torch.argmax(outputs, dim=1).cpu().numpy())
            true_labels.extend(lbls.numpy())

    acc = accuracy_score(true_labels, preds)
    prec = precision_score(true_labels, preds, average='weighted', zero_division=0)
    rec = recall_score(true_labels, preds, average='weighted', zero_division=0)
    f1 = f1_score(true_labels, preds, average='weighted', zero_division=0)

    print(f"Accuracy: {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall: {rec:.4f}")
    print(f"F1 Score: {f1:.4f}")

    cm = confusion_matrix(true_labels, preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(cmap=plt.cm.Blues)
    plt.savefig('eval_confusion_matrix.png')
    print("Confusion matrix saved as eval_confusion_matrix.png")

if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('-D','--dataset_path', required=True, help='Path to manifest.jsonl of evaluation dataset')
    parser.add_argument('-M','--model_path', required=True, help='Path to trained model .pth file')
    args = parser.parse_args()
    evaluate(args)
