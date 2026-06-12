# DistortedCaptchaCracker

An end-to-end deep learning pipeline for recognising 6-character alphanumeric sequences from heavily distorted CAPTCHA images — corrupted by noise, blur, overlapping symbols, shape deformation, and occlusion.

**Author:** Harshit Gautam &nbsp;|&nbsp; **Enrollment:** 24115072 &nbsp;|&nbsp; **Framework:** TensorFlow 2.21

---

## Results

| Metric | Value |
|---|---|
| Test CER | 0.0005 (0.046%) |
| Character Accuracy | **99.954%** |
| Exact CAPTCHA Accuracy | **99.72%** (3,989 / 4,000) |
| Total Errors | 11 out of 4,000 test samples |
| Training Epochs | 50 (val_loss improved every epoch) |
| Best val_loss | 0.0109 (epoch 50) |

---

## Architecture — CRNN + CTC

```
Input (100×200×1 grayscale)
    ↓
Conv2D(64) → MaxPool(2×2)           # → (50, 100, 64)
Conv2D(128) → MaxPool(2×2)          # → (25, 50, 128)
Conv2D(256) + BatchNorm             # → (25, 50, 256)
Conv2D(512) + BatchNorm             # → (25, 50, 512)
    ↓
Permute(2,1,3) → Reshape            # → (50, 12800)  width becomes time axis
Dense(512, relu)                    # → (50, 512)
    ↓
BiLSTM(512) → Dropout(0.4)
BiLSTM(512) → Dropout(0.4)
    ↓
Dense(32, softmax)  [char_probs]    # → (50, 32)
    ↓
CTCLayer  →  CTC Loss
```

**Total parameters:** 18,633,760 (71.08 MB)

---

## Dataset

- **Source:** [cig_ps dataset](https://www.kaggle.com/) — 20,000 CAPTCHA images + `train-labels.csv`
- **Format:** Grayscale PNG images, 6-character alphanumeric labels
- **Vocabulary:** 38 characters — digits `0–9`, uppercase letters (no `I`, `L`, `O`), and symbols `+ - .` plus `a`, `r`
- **After cleaning:** 19,998 samples (2 malformed rows removed — label length ≠ 6)

### Data Split

| Split | Samples | Fraction | Purpose |
|---|---|---|---|
| Train | 14,398 | 72% | Model training |
| Val | 1,600 | 8% | EarlyStopping / LR scheduling |
| Test | 4,000 | 20% | Final held-out CER evaluation |

---

## Repository Structure

```
DistortedCaptchaCracker/
│
├── notebook/
│   └── DistortedCaptchaCracker.ipynb   # Full pipeline — run top to bottom
│
├── data/                                # Not tracked by git (see .gitignore)
│   ├── train-labels.csv
│   └── train_images/
│       ├── train-0.png
│       └── ...
│
├── .gitignore
├── requirements.txt
└── README.md
```

---

## How to Run

### On Google Colab (recommended — free T4 GPU)

1. Upload `cig_ps.zip` to Colab or mount Google Drive
2. Open `DistortedCaptchaCracker.ipynb` in Colab
3. Set runtime to **GPU** (Runtime → Change runtime type → T4 GPU)
4. Run all cells top to bottom

> Training takes ~1.5–2 hours on a T4 GPU for 50 epochs over 14,398 samples.

### Locally

```bash
git clone https://github.com/<your-username>/DistortedCaptchaCracker.git
cd DistortedCaptchaCracker

pip install -r requirements.txt

# Place your dataset:
# data/train-labels.csv
# data/train_images/*.png

jupyter notebook notebook/DistortedCaptchaCracker.ipynb
```

---

## Key Engineering Decisions

| Decision | Why |
|---|---|
| `StringLookup` for vocab | Consistent index mapping across encode → decode pipeline |
| `Permute` before `Reshape` | Moves width (50) to time axis — without it, height and channel axes mix incorrectly |
| Shared `preprocess_image` | Single function for train, val, and test — eliminates preprocessing mismatch |
| `validation_data=val_ds` instead of `validation_split` | `validation_split` is incompatible with `tf.data.Dataset`; explicit `val_ds` avoids the error |
| Labels kept as original strings | Avoids index-shift bug when re-decoding CTC-encoded tensors through `StringLookup` |
| CTC Loss via `add_loss()` | Standard `model.compile()`/`fit()` with no custom loss argument |

---

## Training Callbacks

| Callback | Config | Purpose |
|---|---|---|
| `EarlyStopping` | patience=10, restore_best_weights=True | Stop when val_loss stagnates |
| `ReduceLROnPlateau` | factor=0.5, patience=3 | Halve LR on plateau |
| `ModelCheckpoint` | save_best_only=True → `best_crnn.keras` | Persist best checkpoint |

Initial LR: `5e-4` (Adam) → reduced to `1.25e-4` after plateau at epoch ~22

---

## Error Analysis

Only **11 errors** on 4,000 test samples — all single edit-distance mismatches on visually similar characters:

```
Actual     Predicted  Edit Dist
7TGYYS  →  77GYYS     1         (7 → 7, T confused with 7)
JDJTCT  →  JDJTCC     1         (T → C)
RPP7N6  →  PPP7N6     1         (R → P)
VYJQT9  →  VYJQT6     1         (9 → 6)
...
```

Common confusion pairs: `7/T`, `R/P`, `9/6`, `4/Y`, `B/H`, `X/R`
