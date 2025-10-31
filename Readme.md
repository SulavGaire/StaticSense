# StaticSense: Static Object Detection using Wi-Fi CSI (Supporting Material)

This repository provides **supporting material** for the paper  
**"StaticSense: Static Object Detection using Wi-Fi Channel State Information"**.

## 📁 Contents
- `train.py` and `eval.py` — original training and evaluation scripts.
- `data_sample/` — a small demo dataset of CSI data. 
- `Real_outputs/` — Final Outputs of the real research.
- `sample_outputs/` — pretrained model checkpoint and example metrics.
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
