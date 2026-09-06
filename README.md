# Amazon ML Challenge 2025: Smart Product Pricing

**Authors**: Madhav Dhage, Parijat Goyal, Uday Om Srivastava and Sarthak Modanwal
**Final Rank**: **Top 10% (712 / 7,200+)**

## 1. Project Overview

This repository contains our solution for the Amazon ML Challenge 2025, a competition focused on predicting product prices from multimodal data (images, text, and metadata). Our final model, a custom 3-branch deep learning architecture, achieved a best validation score of **48% SMAPE**, securing a place in the top 10% of a highly competitive field.

The core innovation of our approach lies in a fusion strategy, which combines multiple explicit interaction features with processed embeddings from four different state-of-the-art models, allowing our network to capture an exceptionally nuanced understanding of each product.

---

## 2. Methodology

Our approach was an iterative process of increasing complexity, focusing on two pillars: rich feature engineering and a sophisticated deep learning architecture to process those features.

### 2.1. Data Preprocessing & Feature Engineering

The quality of our input data was paramount. Our preprocessing pipeline involved several key steps:

* **Data Cleaning:** We systematically removed extreme price outliers using the **Interquartile Range (IQR) method** and cleaned the raw `catalog_content` by removing redundant strings (e.g., "Bullet points," "Product description").

* **Target Transformation:** To align our training objective with the SMAPE evaluation metric, we transformed the target variable (price) using a **logarithm function (`np.log1p`)**, which stabilizes training and optimizes for relative error.

* **Feature Extraction:** We created three distinct sets of features to provide a comprehensive view of each product:

    1.  **Combined Image Features (2048-dim):** Concatenated embeddings from **ConvNeXt-Large** (for pure visual quality) and **CLIP ViT** (for vision-language alignment).

    2.  **Combined Text Features (1536-dim):** Concatenated embeddings from two top-tier language models: **`intfloat/e5-large-v2`** and the **CLIP text encoder**.

    3.  **Engineered Tabular Features (26-dim):** Extracted high-signal, structured data like **Item Pack Quantity (IPQ)** and **Brand** using regex and one-hot encoding.

* **Feature Scaling:** All dense embeddings and numerical tabular features were standardized using `StandardScaler`.

### 2.2. Model Architecture

Our final model is a custom **3-Branch "Ultimate Fusion" Network** built in PyTorch. Each data modality is processed by its own dedicated deep neural network branch before being intelligently combined.

**Architecture Details:**

1.  **Deep "Expander" Branches:** Both the image and text features are processed through deep MLP branches (`input -> 256 -> 128`) to learn rich, distilled representations.

2.  **"Kitchen Sink" Fusion:** The model creates a comprehensive set of interaction features by combining:
    * The pure processed image and text features.
    * A learned **Luong Attention** context vector (using text to "query" the image).
    * An **"agreement"** feature (`img * txt`).
    * A **"difference"** feature (`|img - txt|`).

3.  **Deep Fusion Head:** All these features are concatenated with the processed tabular features and fed into a final, very deep MLP (`672 -> 512 -> ... -> 1`) with aggressive regularization to make the final price prediction.



---

## 3. Training & Results

### 3.1. Training Strategy

Taming our highly complex neural network was critical. We employed a suite of advanced techniques:

* **Loss Function:** `MSELoss` on the log-transformed prices.
* **Initialization:** Kaiming (He) Normal Initialization for all linear layers.
* **Regularization:** An aggressive combination of high-rate **Dropout** (up to 0.75), **BatchNorm**, **Weight Decay (L2)**, and **Gradient Clipping**.
* **Optimizations:** A `ReduceLROnPlateau` learning rate scheduler and **Early Stopping** to automatically save the best-performing model based on the validation SMAPE score.

### 3.2. Performance

Our final model achieved a best validation score of **48% SMAPE**. The training curves below demonstrate the learning progression and the effectiveness of our regularization techniques in controlling overfitting.
---
