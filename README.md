# 🍎 Fruit Classification System

A deep-learning fruit classifier built with **MobileNetV2 Transfer Learning** and a **Streamlit** GUI. The system identifies 10 fruit types, reports a confidence score, and maps each fruit to a sorting bin.

---

## 📁 Project Structure

```
Fruit_Classification_Project/
├── MY_data/
│   ├── train/                  ← Training images (80% used for train, 20% for val)
│   │   ├── Apple/
│   │   ├── Banana/
│   │   └── … (10 classes)
│   └── test/                   ← Held-out test images
│       └── … (same structure)
│
├── models/
│   ├── best_fruit_model.h5     ← Saved after training
│   ├── confusion_matrix.png
│   └── training_history.png
│
├── src/
│   ├── config.py               ← All hyperparameters & paths
│   ├── preprocessing.py        ← Data generators & image loading
│   ├── train.py                ← Training script (MobileNetV2)
│   ├── predict_fruit.py        ← CLI prediction tool
│   └── utils.py                ← Bin mapping, evaluation, plotting
│
├── app/
│   └── app.py                  ← Streamlit web app
│
├── setup_dataset.py            ← Creates folder structure
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation (VS Code)

### 1. Clone / open the project folder in VS Code

```bash
cd Fruit_Classification_Project
```

### 2. Create a virtual environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## 🗂️ Prepare Your Dataset

### Option A – Use Kaggle's Fruits 360 dataset (recommended)
1. Download from https://www.kaggle.com/datasets/moltean/fruits
2. Copy class folders into `MY_data/train/` and `MY_data/test/`

### Option B – Use your own images
```bash
# Create folder structure first
python setup_dataset.py
```
Then place images inside the corresponding fruit folders.  
Minimum recommended: **50 images per class for training**, 10 for testing.

---

## 🚀 How to Train

```bash
# From the project root
python src/train.py
```

Training runs in **two phases**:
1. **Phase 1** – Only the classification head is trained (base frozen).
2. **Phase 2** – Top 30 layers of MobileNetV2 are unfrozen for fine-tuning.

After training:
- Best model → `models/best_fruit_model.h5`
- Accuracy/loss plots → `models/training_history.png`
- Confusion matrix → `models/confusion_matrix.png`

---

## 🔮 CLI Prediction

```bash
python src/predict_fruit.py
# Then enter the full path to your image when prompted
```

Output example:
```
Fruit       : Apple
Confidence  : 97.43%
Sorting Bin : Bin A
```

---

## 🖥️ Run the Streamlit App

```bash
streamlit run app/app.py
```

The browser opens automatically at `http://localhost:8501`.  
Upload any fruit image and click **Predict**.

---

## 📦 Sorting Bin Mapping

| Fruit       | Bin   |
|-------------|-------|
| Apple       | Bin A |
| Banana      | Bin B |
| Orange      | Bin C |
| Mango       | Bin D |
| Strawberry  | Bin E |
| Kiwi        | Bin F |
| Pear        | Bin G |
| Grape       | Bin H |
| Pineapple   | Bin I |
| Watermelon  | Bin J |

---

## 📊 Evaluation Metrics

The training script automatically computes:
- Accuracy, Precision, Recall, F1-score (per class)
- Confusion matrix (saved as PNG)

---

## 🛠️ Configuration

All settings are in `src/config.py`:

| Parameter          | Default | Description               |
|--------------------|---------|---------------------------|
| `IMG_SIZE`         | 224×224 | Input image dimensions    |
| `BATCH_SIZE`       | 16      | Training batch size       |
| `EPOCHS`           | 30      | Total epochs (each phase) |
| `LEARNING_RATE`    | 1e-4    | Initial learning rate     |
| `CONFIDENCE_THRESHOLD` | 60% | Low-confidence warning  |

---

## 📋 Requirements

- Python 3.9 – 3.11
- TensorFlow 2.10+
- See `requirements.txt` for full list
