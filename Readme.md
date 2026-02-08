# StaticSense: Static Object Detection using Wi-Fi CSI (Supporting Material)

This repository provides **supporting material** for the paper  
**"StaticSense: Static Object Detection using Wi-Fi Channel State Information"**.

Accepted at IEEE ICTP 2026 [StaticSense — Full Paper (PDF)](./StaticSense.pdf)

## 📁 Contents
- `train.py` and `eval.py` — original training and evaluation scripts.
- `data_sample/` — a small demo dataset of CSI data. 
- `Paper/` — Final Outputs of the real research.
- `requirements.txt` — Python dependencies.

## ⚙️ Quick Start
```bash
# 1. Create environment
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# 2. Train on sample (optional small-scale demo)
python train.py -D data_sample/dataset_train/manifest.jsonl

# 3. Evaluate using pretrained model
python eval.py -D data_sample/dataset_test/manifest.jsonl -M sample_outputs/best_csi_resnet.pth

Outputs (confusion matrix, metrics, etc.) will be saved in sample_outputs/.

```

## 📊 About the Sample Data

Only a tiny subset of the original dataset is included to demonstrate authenticity and reproducibility.
The full dataset and all classes remain private due to institutional policy.

For research collaboration or dataset access, please contact:
📧 sulavgaire@gmail.com



---
## 📄 Paper (PDF)

[StaticSense — Full Paper (PDF)](./StaticSense.pdf)
### Figures

<figure>
    <img src="./paper/BeforeAfter.png" alt="Before/After example" style="width:100%; max-width:200px; max-height:100px; object-fit:contain;">
    <figcaption><em>Figure 1 — Before/After signal processing.</em></figcaption>
</figure>

<figure>
    <img src="./paper/Datacollection.png" alt="Data collection and sensor placement" style="width:100%; max-width:200px; max-height:100px; object-fit:contain;">
    <figcaption><em>Figure 2 — Data collection pipeline.</em></figcaption>
</figure>

<figure>
    <img src="./paper/signalProcessing.png" alt="Signal processing and feature extraction pipeline" style="width:100%; max-width:200px; max-height:100px; object-fit:contain;">
    <figcaption><em>Figure 3 — Signal processing and feature extraction pipeline.</em></figcaption>
</figure>

<figure>
    <img src="./paper/outputs/train_val_accuracy.png" alt="Training and validation accuracy over epochs" style="width:100%; max-width:200px; max-height:100px; object-fit:contain;">
    <figcaption><em>Figure 4 — Training and validation accuracy over epochs.</em></figcaption>
</figure>

<figure>
    <img src="./paper/outputs/loss_curve.png" alt="Training loss curve" style="width:100%; max-width:200px; max-height:100px; object-fit:contain;">
    <figcaption><em>Figure 5 — Training loss curve.</em></figcaption>
</figure>

<figure>
    <img src="./eval_confusion_matrix.png" alt="Evaluation confusion matrix" style="width:100%; max-width:200px; max-height:100px; object-fit:contain;">
    <figcaption><em>Figure 6 — Evaluation confusion matrix.</em></figcaption>
</figure>
