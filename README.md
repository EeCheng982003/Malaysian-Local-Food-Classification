# Malaysian Local Food Classification (9 Classes)

Interactive deep learning image classification dashboard and end-to-end training pipeline comparing **Feedforward Neural Network (MLP)**, **Convolutional Neural Networks (CustomCNN & ResNet-50)**, and **Vision Transformer (ViT-Small)** on Malaysian local cuisine.

- **Live Dashboard:** [Open Streamlit Dashboard](https://malaysian-local-food-classification-kczw9n6xnphjwa4qu53dpi.streamlit.app/) (`https://malaysian-local-food-classification-kczw9n6xnphjwa4qu53dpi.streamlit.app/`)
- **GitHub Repository:** [EeCheng982003/Malaysian-Local-Food-Classification](https://github.com/EeCheng982003/Malaysian-Local-Food-Classification)
- **Dataset:** [Malaysia Food 11 (Kaggle — `karkengchan/malaysia-food-11`)](https://www.kaggle.com/datasets/karkengchan/malaysia-food-11)

---

## 1. Project Overview & Scope

Automated recognition of local Malaysian dishes supports digital dietary tracking, nutrition logging, and smart cafeteria billing. This project uses the **9 Malaysian local food categories** from `karkengchan/malaysia-food-11`, explicitly excluding the 2 Western categories (`hamburger` and `fish_and_chips`):

> `fried_noodles`, `fried_rice`, `kaya_toast`, `laksa`, `mixed_rice`, `nasi_lemak`, `popiah`, `roti_canai`, `satay`

### Data Cleaning Summary (Performed *Before* Splitting)
| Step | Count |
| :--- | ---: |
| Raw images (9 classes × 1,000) | 9,000 |
| Disguised WebP files detected & converted to RGB JPEG | 73 |
| Corrupt / unreadable files removed (AVIF header `nasi_lemak/918.jpg`) | 1 |
| Exact MD5 duplicates removed (79 within-class, 9 cross-class) | 88 |
| Near-duplicates removed via `phash` ≤ 2 (37 within-class, 2 cross-class) | 39 |
| **Final clean dataset** | **8,872** |

Stratified split (`seed=42`): **70% Train / 15% Validation / 15% Test** (saved in `split_manifest.csv`).

---

## 2. Models Implemented & Test-Set Results (3 Distinct Deep Learning Families)

All 4 architectures are implemented in [`src/models.py`](src/models.py) and trained in [`notebooks/train_malaysia_food_9.ipynb`](notebooks/train_malaysia_food_9.ipynb). Evaluated on the **exact same unseen stratified test set (1,331 images)**:

| Model | Family | Input | Test Acc | Macro Precision | Macro Recall | Macro F1 | Total Params | Weights Size | GPU / CPU Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ViT-Small** (`vit_small_patch16_224`) | Vision Transformer | 224×224 | **94.06%** | **0.9408** | **0.9407** | **0.9405** | 21.67M | 82.72 MB | 5.61 / 111.32 ms |
| **ResNet-50** *(pretrained)* | CNN (Pretrained) | 224×224 | 89.78% | 0.8985 | 0.8975 | 0.8976 | 24.03M | 91.99 MB | 6.54 / 118.80 ms |
| **CustomCNN** *(ablation, from scratch)* | CNN (Ablation) | 224×224 | 76.41% | 0.7600 | 0.7639 | 0.7585 | 1.70M | 6.52 MB | 1.37 / 48.58 ms |
| **MLP Baseline** | Feedforward NN | 64×64 | 34.03% | 0.3418 | 0.3410 | 0.3335 | 6.43M | 24.53 MB | 0.26 / 1.52 ms |

**Why ViT-Small was selected for deployment:** It outperforms ResNet-50 on **every dimension** — **+4.28% Test Accuracy**, **+0.0429 Macro-F1**, **smaller checkpoint** (82.72 MB vs 91.99 MB), fewer total & trainable parameters (7.1M vs 15.5M trainable), and faster single-image latency on both GPU (5.61 vs 6.54 ms) and CPU (111.32 vs 118.80 ms).

### Per-Class Test F1 Scores (`ViT-Small` vs `ResNet-50` vs `CustomCNN` vs `MLP`)
| Dish Class | Support | ViT-Small | ResNet-50 | CustomCNN | MLP Baseline |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `fried_noodles` | 137 | **0.9386** | 0.8686 | 0.7709 | 0.3563 |
| `fried_rice` | 150 | **0.9627** | 0.9199 | 0.8591 | 0.3154 |
| `kaya_toast` | 149 | **0.9635** | 0.9110 | 0.7492 | 0.2286 |
| `laksa` | 150 | **0.9416** | 0.9115 | 0.7771 | 0.3423 |
| `mixed_rice` | 150 | **0.8754** | 0.8289 | 0.6760 | 0.3103 |
| `nasi_lemak` | 148 | **0.9356** | 0.8737 | 0.8269 | 0.4339 |
| `popiah` | 148 | **0.9236** | 0.8742 | 0.5242 | 0.2756 |
| `roti_canai` | 149 | **0.9627** | 0.9342 | 0.8323 | 0.2881 |
| `satay` | 150 | **0.9608** | 0.9568 | 0.8113 | 0.4512 |

> *Note: ViT-Small's best checkpoint was saved at epoch 11 (`val_acc=0.9376, val_macro_f1=0.9377`); the Colab session disconnected before `history_vit_small.csv` was written at the end of the training loop. Full unseen test-set evaluation metrics and plots were generated from the saved checkpoints using Sections 14–17 of [`notebooks/train_malaysia_food_9.ipynb`](notebooks/train_malaysia_food_9.ipynb).*

---

## 3. Repository Structure

```text
├── app.py                          # Interactive Streamlit dashboard (Live Classifier + Benchmark)
├── src/
│   ├── __init__.py
│   └── models.py                   # MLP, CustomCNN, ResNet-50, and ViT-Small definitions
├── notebooks/
│   └── train_malaysia_food_9.ipynb # Full Colab training, cleaning, EDA, split & evaluation pipeline
├── models/
│   ├── best_vit_small.pth          # Selected winning model weights (82.7 MB)
│   ├── class_names.json            # Class index mapping & per-model normalization stats
│   └── results_summary.json        # Full experiment metadata & test-set summary
├── samples/                        # 9 built-in sample dish images (1 per class)
├── assets/
│   ├── cleaning_report.csv         # Per-class cleaning counts
│   ├── eda_image_stats.csv         # Resolution & file-size EDA table
│   ├── model_comparison.csv        # 4-model test-set comparison metrics
│   ├── per_class_metrics.csv       # Per-class Precision/Recall/F1 for all 4 models
│   ├── history_*.csv               # Per-epoch training logs
│   └── plots/                      # Report & dashboard visualizations (14 PNGs)
├── .streamlit/config.toml          # Streamlit theme & upload settings
├── requirements.txt                # CPU-only PyTorch + Streamlit dependencies
├── .gitignore
└── README.md
```

---

## 4. Dataset Access Instructions

The raw dataset (~1.5 GB) is **not committed to Git** (exceeds GitHub's 100 MB per-file limit).

1. **Direct Kaggle page:** https://www.kaggle.com/datasets/karkengchan/malaysia-food-11
2. **Automatic download in Colab (used by `notebooks/train_malaysia_food_9.ipynb`):**
   ```python
   import kagglehub
   path = kagglehub.dataset_download("karkengchan/malaysia-food-11")
   ```
   Only the 9 Malaysian local food folders are loaded; `hamburger` and `fish_and_chips` are automatically ignored.

---

## 5. Trained Model Files

- **Included directly in this repository:** `models/best_vit_small.pth` (82.7 MB — deployed model in the live dashboard).
- **Other checkpoints (`best_mlp.pth`, `best_customcnn.pth`, `best_resnet50.pth`):** Reproduce by running [`notebooks/train_malaysia_food_9.ipynb`](notebooks/train_malaysia_food_9.ipynb) on Google Colab T4 GPU.

---

## 6. How to Run Locally

```bash
git clone https://github.com/EeCheng982003/Malaysian-Local-Food-Classification.git
cd Malaysian-Local-Food-Classification
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## 7. Training & Evaluation Instructions (Google Colab)

1. Open [`notebooks/train_malaysia_food_9.ipynb`](notebooks/train_malaysia_food_9.ipynb) in Google Colab and select **Runtime → Change runtime type → T4 GPU**.
2. Run all cells — the notebook mounts Google Drive, downloads the dataset via `kagglehub`, cleans and deduplicates all images, creates the stratified 70/15/15 split, trains all 4 models with AMP + `AdamW` + `CosineAnnealingLR` + early stopping, evaluates all checkpoints on the unseen test set (Sections 14–17), and saves outputs to `/content/drive/MyDrive/AI-Asgmt2/outputs/`.

---

## 8. Deployment

This dashboard is deployed on **Streamlit Community Cloud** from the `main` branch (`app.py`):

- **Live URL:** https://malaysian-local-food-classification-kczw9n6xnphjwa4qu53dpi.streamlit.app/
- **Hibernation Note:** On Streamlit Community Cloud's free tier, inactive apps sleep after ~12 hours. Any visitor can click **"Yes, get this app back up!"** (no login required) and wait ~30–60 seconds for the dashboard to wake automatically.
- **Dependencies:** `requirements.txt` installs CPU-only PyTorch wheels for fast startup and low memory usage, loading `models/best_vit_small.pth` directly from this repository.

To deploy your own fork: sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub → **New app** → select this repository, branch `main`, main file `app.py` → **Deploy**.

---

## 9. Dashboard Features

- **Upload Image**, **Camera Input**, and **9 Built-in Sample Dishes** for instant testing
- Real-time **Top-1 Predicted Dish**, **Confidence Score (%)**, and **Inference Time (ms)**
- **Top-3 Confidence Score Bar Chart** + expandable full 9-class probability table
- **Invalid-file & corrupted-image handling:** Catches unreadable/renamed files (`UnidentifiedImageError`, `OSError`, `ValueError`), tiny images (`<32×32 px`), extreme aspect ratios (`>5:1`), and blank/solid-color images
- **Irrelevant / out-of-distribution image gate:** Screens inputs via Top-1 confidence, Top-1/Top-2 margin, and normalized entropy (rejects uncertain/ambiguous photos with a clear error message; shows a warning on borderline predictions)
- **Model Info & Benchmark** tab with cleaning stats, EDA plots, training curves, and model comparison tables
