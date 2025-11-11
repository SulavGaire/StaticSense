import argparse, os, json, ast
import numpy as np
import pandas as pd
from scipy.ndimage import zoom
from scipy.stats import linregress
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay

import torch
from torch import nn, optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import models, transforms

# ---------------- CSI Preprocessing -----------------
sub_idx = np.arange(-64, 64)

def parse_csi(data_str):
    try:
        buf_list = ast.literal_eval(data_str)
        buf_array = np.array(buf_list, dtype=np.int32)
        if len(buf_array) < 256: return None, None
        ht_buf = buf_array[-256:]
        csi_imag = ht_buf[0::2][:128]
        csi_real = ht_buf[1::2][:128]
        csi_complex = csi_real + 1j * csi_imag
        return csi_complex, buf_array
    except:
        return None, None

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
    try:
        df = pd.read_csv(csv_path, header=None)
    except Exception as e:
        print(f"Failed to read CSV {csv_path}: {e}")
        return None, None

    df.columns = ['type','id','mac','rssi','rate','sig_mode','mcs','bandwidth','smoothing','not_sounding',
                  'aggregation','stbc','fec_coding','sgi','noise_floor','ampdu_cnt','channel','secondary_channel',
                  'local_timestamp','ant','sig_len','rx_state','len','first_word','data']
    amplitudes, phases = [], []

    for _, row in df.iterrows():
        if row['type']=='CSI_DATA':
            csi, _ = parse_csi(row['data'])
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

def subtract_empty_box(object_amps, object_phases, empty_amps, empty_phases):
    empty_mean_amp = np.mean(empty_amps, axis=0)
    residual_amp = np.clip(object_amps - empty_mean_amp, 0, None)
    empty_mean_phase = np.angle(np.mean(np.exp(1j * empty_phases), axis=0))
    residual_phase = np.angle(np.exp(1j * (object_phases - empty_mean_phase)))
    return residual_amp, residual_phase

def extract_windows(amps, phases, window_size=128, stride=64, save_dir=None, class_name="", before=False):
    windows = []
    num_time = amps.shape[0]
    for idx, start in enumerate(range(0, num_time-window_size+1, stride)):
        amp_win = amps[start:start+window_size,:]
        phase_win = phases[start:start+window_size,:]

        if save_dir is not None and before:
            os.makedirs(save_dir, exist_ok=True)
            plt.imshow(amp_win, cmap='viridis'); plt.axis('off')
            plt.savefig(f"{save_dir}/{class_name}_win{idx}_amp_before.png"); plt.close()
            plt.imshow(phase_win, cmap='hsv'); plt.axis('off')
            plt.savefig(f"{save_dir}/{class_name}_win{idx}_phase_before.png"); plt.close()

        amp_win = (amp_win - np.min(amp_win)) / (np.max(amp_win) - np.min(amp_win) + 1e-8)
        phase_win = (phase_win + np.pi) / (2 * np.pi)
        amp_resized = zoom(amp_win, (224/window_size, 224/128), order=1)
        phase_resized = zoom(phase_win, (224/window_size, 224/128), order=1)
        window_stack = np.stack([amp_resized, phase_resized], axis=0)

        if save_dir is not None and not before:
            os.makedirs(save_dir, exist_ok=True)
            plt.imshow(amp_resized, cmap='viridis'); plt.axis('off')
            plt.savefig(f"{save_dir}/{class_name}_win{idx}_amp_after.png"); plt.close()
            plt.imshow(phase_resized, cmap='hsv'); plt.axis('off')
            plt.savefig(f"{save_dir}/{class_name}_win{idx}_phase_after.png"); plt.close()

        windows.append(window_stack)
    return windows

# ---------------- Dataset ----------------------
class CSIDataset(Dataset):
    def __init__(self, images, labels, transform=None):
        self.images = images
        self.labels = labels
        self.transform = transform
    def __len__(self):
        return len(self.labels)
    def __getitem__(self, idx):
        img = torch.from_numpy(self.images[idx]).float()
        label = self.labels[idx]
        if self.transform:
            img = self.transform(img)
        return img, label

# ---------------- Training ----------------------
def train(args):
    manifest_path = args.dataset_path
    manifest_dir = os.path.dirname(manifest_path)

    # ---- Load empty entries ----
    empty_amps_all, empty_phases_all = [], []
    with open(manifest_path,'r') as f:
        for line in f:
            entry = json.loads(line)
            if entry.get('tag_name') == 'empty':
                csv_path = os.path.join(manifest_dir, entry['csi_csv_path'])
                amps, phases = load_and_preprocess_csv(csv_path)
                if amps is not None:
                    empty_amps_all.append(amps)
                    empty_phases_all.append(phases)

    if not empty_amps_all:
        print("No empty box data found!")
        return

    empty_amps = np.concatenate(empty_amps_all, axis=0)
    empty_phases = np.concatenate(empty_phases_all, axis=0)

    # ---- Process object entries ----
    all_windows, all_labels = [], []
    class_names = set()
    save_root_before = "outputs/raw_images"
    save_root_after = "outputs/processed_images"

    with open(manifest_path,'r') as f:
        for line in f:
            entry = json.loads(line)
            class_name = entry.get('tag_name','unknown')
            if class_name in ['unknown','empty']: continue
            rel_csv_path = entry.get('csi_csv_path')
            if not rel_csv_path: continue

            csv_path = os.path.join(manifest_dir, rel_csv_path)
            class_names.add(class_name)
            amps_clean, phases = load_and_preprocess_csv(csv_path)
            if amps_clean is not None:
                amps_residual, phases_residual = subtract_empty_box(amps_clean, phases, empty_amps, empty_phases)

                extract_windows(amps_clean, phases, save_dir=os.path.join(save_root_before,class_name), class_name=class_name, before=True)
                windows_after = extract_windows(amps_residual, phases_residual, save_dir=os.path.join(save_root_after,class_name), class_name=class_name, before=False)

                all_windows.extend(windows_after)
                all_labels.extend([class_name]*len(windows_after))

    if not all_windows:
        print("No object data found!")
        return

    class_names = sorted(list(class_names))
    class_map = {name:i for i,name in enumerate(class_names)}
    y_labels = [class_map[label] for label in all_labels]

    X_train, X_val, y_train, y_val = train_test_split(all_windows, y_labels, test_size=0.3, stratify=y_labels, random_state=42)

    class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
    sample_weights = [class_weights[label] for label in y_train]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    transform = transforms.Compose([transforms.RandomHorizontalFlip(), transforms.RandomRotation(10)])
    train_dataset = CSIDataset(X_train, y_train, transform=transform)
    val_dataset = CSIDataset(X_val, y_val)
    train_loader = DataLoader(train_dataset, batch_size=16, sampler=sampler)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.conv1 = nn.Conv2d(2, 64, kernel_size=7, stride=2, padding=3, bias=False)
    model.fc = nn.Linear(model.fc.in_features, len(class_names))
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)

    epochs = 50
    train_losses, train_accs = [], []
    val_losses, val_accs, val_prec, val_rec, val_f1 = [], [], [], [], []
    best_f1 = 0
    os.makedirs('outputs', exist_ok=True)

    for epoch in range(epochs):
        # --- Training ---
        model.train()
        running_loss = 0.0
        train_preds, train_true = [], []

        for inputs, lbls in train_loader:
            inputs, lbls = inputs.to(device), lbls.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, lbls)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

            train_preds.extend(torch.argmax(outputs, dim=1).cpu().numpy())
            train_true.extend(lbls.cpu().numpy())

        train_loss = running_loss / len(train_loader)
        train_acc = accuracy_score(train_true, train_preds)
        train_losses.append(train_loss)
        train_accs.append(train_acc)

        # --- Validation ---
        model.eval()
        val_preds, val_true = [], []
        val_loss = 0
        with torch.no_grad():
            for inputs, lbls in val_loader:
                inputs, lbls = inputs.to(device), lbls.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, lbls)
                val_loss += loss.item()
                val_preds.extend(torch.argmax(outputs, dim=1).cpu().numpy())
                val_true.extend(lbls.cpu().numpy())

        val_loss /= len(val_loader)
        val_losses.append(val_loss)
        val_acc = accuracy_score(val_true, val_preds)
        val_prec_score = precision_score(val_true, val_preds, average='weighted', zero_division=0)
        val_rec_score = recall_score(val_true, val_preds, average='weighted', zero_division=0)
        val_f1_score = f1_score(val_true, val_preds, average='weighted', zero_division=0)

        val_accs.append(val_acc)
        val_prec.append(val_prec_score)
        val_rec.append(val_rec_score)
        val_f1.append(val_f1_score)

        print(f"Epoch {epoch+1}/{epochs} TrainLoss:{train_loss:.4f} TrainAcc:{train_acc:.4f} "
              f"ValLoss:{val_loss:.4f} ValAcc:{val_acc:.4f} ValF1:{val_f1_score:.4f}")

        if val_f1_score > best_f1:
            best_f1 = val_f1_score
            torch.save(model.state_dict(),'outputs/best_csi_resnet.pth')

    # --- Save plots ---
    plt.figure()
    plt.plot(range(1, epochs+1), train_losses, label='Train Loss')
    plt.plot(range(1, epochs+1), val_losses, label='Val Loss')
    plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.legend()
    plt.savefig('outputs/loss_curve.png')

    plt.figure()
    plt.plot(range(1, epochs+1), train_accs, label='Train Accuracy')
    plt.plot(range(1, epochs+1), val_accs, label='Validation Accuracy')
    plt.xlabel('Epoch'); plt.ylabel('Accuracy'); plt.legend()
    plt.savefig('outputs/train_val_accuracy.png')

    plt.figure()
    plt.plot(range(1, epochs+1), val_accs, label='Val Accuracy')
    plt.plot(range(1, epochs+1), val_prec, label='Val Precision')
    plt.plot(range(1, epochs+1), val_rec, label='Val Recall')
    plt.plot(range(1, epochs+1), val_f1, label='Val F1')
    plt.xlabel('Epoch'); plt.ylabel('Metrics'); plt.legend()
    plt.savefig('outputs/val_metrics.png')

    # --- Confusion matrix ---
    cm = confusion_matrix(val_true, val_preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(cmap=plt.cm.Blues)
    plt.savefig('outputs/confusion_matrix.png')

    # --- Save metrics table ---
    metrics_df = pd.DataFrame({
        "Epoch": list(range(1, epochs+1)),
        "Train_Loss": train_losses,
        "Train_Accuracy": train_accs,
        "Val_Loss": val_losses,
        "Val_Accuracy": val_accs,
        "Val_Precision": val_prec,
        "Val_Recall": val_rec,
        "Val_F1": val_f1
    })
    metrics_df.to_csv("outputs/metrics_table.csv", index=False)
    print("\n=== Final Metrics Table ===")
    print(metrics_df.tail())  # Show last few epochs

    print("\nTraining finished. Outputs saved in 'outputs/' (model, plots, metrics).")

if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('-D','--dataset_path', type=str, required=True, help='Path to manifest.jsonl')
    args = parser.parse_args()
    train(args)
