# 🚗 Indian Vehicle Classification using VGG16

A deep learning project that classifies Indian road vehicles into 5 categories using **Transfer Learning with VGG16** on Google Colab. The model is trained on the **Datacluster Labs Indian Vehicle Dataset** and achieves classification through a two-stage approach: base model training followed by fine-tuning.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Vehicle Classes](#vehicle-classes)
- [Project Structure](#project-structure)
- [Dataset](#dataset)
- [Model Architecture](#model-architecture)
- [Results](#results)
- [How to Run](#how-to-run)
- [Requirements](#requirements)
- [Acknowledgements](#acknowledgements)

---

## Overview

This project builds an image classification pipeline for Indian vehicles using:
- **VGG16** pretrained on ImageNet (transfer learning)
- **Google Colab** with GPU acceleration
- **TensorFlow / Keras** for model building and training
- A two-phase training strategy: feature extraction → fine-tuning

---

## Vehicle Classes

The model classifies images into **5 categories** of Indian road vehicles:

| Class | Description |
|-------|-------------|
| 🛺 Auto | Three-wheeled auto rickshaws |
| 🚌 Bus | Passenger buses |
| 🚐 Tempo Traveller | Multi-purpose mini vans |
| 🚜 Tractor | Agricultural tractors |
| 🚛 Truck | Heavy commercial trucks |

---

## Project Structure

```
Vehicle_Classification_VGG16_Google_Colab.ipynb
│
├── 1. Data Preprocessing
│   ├── Environment setup & GPU check
│   ├── Import libraries
│   ├── Mount Google Drive
│   ├── Data cleaning (corrupted image removal)
│   └── Train / Validation / Test split (70 / 15 / 15)
│
├── 2. Model Building
│   ├── Load VGG16 base (ImageNet weights, frozen layers)
│   ├── Add custom classification head
│   └── Compile with Adam optimizer
│
├── 3. Training (Base Model)
│   └── Train for 20 epochs with EarlyStopping & ModelCheckpoint
│
├── 4. Fine Tuning
│   ├── Unfreeze last 5 VGG16 layers
│   ├── Recompile with lower learning rate (1e-4)
│   └── Train for 10 additional epochs
│
└── 5. Evaluation & Visualization
    ├── Loss & accuracy plots
    ├── Confusion matrix
    └── Random prediction visualization
```

---

## Dataset

This project uses the **Datacluster Labs Indian Vehicle Dataset**, a challenging collection of vehicle images captured across 1000+ urban and rural areas in India under varied lighting conditions and viewpoints.

> ⚠️ **The dataset is not included in this repository.** It is exclusively owned by Datacluster Labs.
>
> To access the dataset, contact: **sales@datacluster.ai**
> More info: [www.datacluster.ai](https://www.datacluster.ai)

**Expected directory structure on Google Drive:**

```
MyDrive/Machine_Learning/Dataset/Vehicle_Dataset/
├── Train/
│   ├── Auto/
│   ├── Bus/
│   ├── Tempo Traveller/
│   ├── Tractor/
│   └── Truck/
├── Val/
│   └── ...
└── Test/
    └── ...
```

---

## Model Architecture

```
Input (224 × 224 × 3)
    ↓
VGG16 Base (pretrained on ImageNet)
    ↓
Global Average Pooling
    ↓
Dense (256, ReLU)
    ↓
Dropout (0.5)
    ↓
Dense (5, Softmax)   ← 5 vehicle classes
```

**Training strategy:**
- **Phase 1 (Base model):** VGG16 layers frozen, only custom head trained — 20 epochs
- **Phase 2 (Fine-tuning):** Last 5 VGG16 layers unfrozen, learning rate reduced to `1e-4` — 10 more epochs

**Callbacks used:** `EarlyStopping`, `ModelCheckpoint`, `ReduceLROnPlateau`

---

## Results

| Phase | Training Accuracy | Validation Accuracy |
|-------|:-----------------:|:-------------------:|
| Base Model | — | — |
| Fine-Tuned | — | — |

> Fill in your actual accuracy values after training.

---

## How to Run

1. **Open the notebook in Google Colab**

2. **Set up Google Drive** — make sure the dataset is placed at:
   ```
   MyDrive/Machine_Learning/Dataset/Vehicle_Dataset/
   ```

3. **Run all cells in order** — the notebook handles:
   - Data cleaning
   - Train/val/test splitting
   - Model creation, training, and fine-tuning
   - Saving the model as `Vehicle_Identifier.h5`

4. **Predict on new images** using the `make_prediction()` function at the end of the notebook.

---

## Requirements

All dependencies run natively in Google Colab. Key libraries:

```
tensorflow==2.9.1
keras
numpy
matplotlib
scikit-learn
Pillow
tqdm
```

---

## Acknowledgements

- **Dataset:** [Datacluster Labs](https://www.datacluster.ai) — Indian Vehicle Image Dataset
- **Base Model:** VGG16 by Visual Geometry Group, Oxford ([paper](https://arxiv.org/abs/1409.1556))
- **Framework:** TensorFlow / Keras
- **Environment:** Google Colaboratory
