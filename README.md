# DICAM-Based Underwater Image Enhancement: Loss Refinement and Fine-Tuning

## 📌 Overview
This repository contains the codebase and implementation details for our Master's Thesis Project (MTP) focused on reversing physical degradation in liquid mediums. Specifically, this project provides an experimental analysis of optimization strategies for underwater image enhancement using the DICAM (Deep Image Color Attention Map) framework and the paired EUVP dataset. 

Underwater images frequently suffer from reduced visibility, color distortion, and low contrast due to light absorption and suspended particles. To address this, we evaluate the impact of replacing standard Mean Absolute Error (MAE) with Charbonnier loss, alongside extended training and targeted fine-tuning strategies.

---

## 🚀 Key Contributions
* **Loss Refinement:** We replaced the conventional MAE reconstruction loss with Charbonnier loss to analyze its impact on optimization smoothness and structural preservation.
* **Extended Training & Fine-Tuning:** The baseline DICAM framework was trained for 120 epochs and subsequently fine-tuned using the best validation checkpoint to study convergence stability.
* **Comprehensive Evaluation:** The models are quantitatively evaluated using Structural Similarity Index Measure (SSIM), Peak Signal-to-Noise Ratio (PSNR), Mean Squared Error (MSE), Underwater Image Quality Measure (UIQM), and Underwater Color Image Quality Evaluation (UCIQE).

---

## 🧠 Methodology & Mathematical Formulation

### 1. Charbonnier Loss Optimization (`train_euvp_charbonier.py`)
To improve optimization smoothness, MAE is replaced with Charbonnier loss, a differentiable approximation of the L1 loss.

$$L_{Charbonnier}=\frac{1}{N}\sum_{i=1}^{N}\sqrt{(x_{i}-y_{i})^{2}+\epsilon}$$

The total objective function during this phase incorporates SSIM loss, perceptual VGG loss, and color consistency loss:

$$L_{total}=L_{Charbonnier}+\lambda_{1}L_{SSIM}+\lambda_{2}L_{VGG}+\lambda_{3}L_{color}$$

Where $\lambda_{1}=0.5$, $\lambda_{2}=0.1$, and $\lambda_{3}=0.05$.

### 2. Fine-Tuning Strategy (`train_finetune.py`)
Following the 120-epoch baseline training, the model is fine-tuned for 20 additional epochs with a reduced learning rate of $1 \times 10^{-5}$. A color statistics loss is introduced to match the channel-wise mean and standard deviation between predicted and target images:

$$L_{color}=|\mu(x)-\mu(y)|+|\sigma(x)-\sigma(y)|$$

---

## 📊 Quantitative Results
The experimental results demonstrate that while the baseline model achieves the highest SSIM and PSNR, Charbonnier loss stabilizes convergence, and fine-tuning noticeably improves underwater color metrics like UCIQE. 

| Method | SSIM | PSNR | MSE | UIQM | UCIQE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline DICAM** | 0.8783 | 25.7193 | 0.00378 | 2.7310 | 0.5069 | 
| **DICAM Charbonnier Loss** | 0.8754 | 25.4901 | 0.00397 | 2.7063 | 0.5130 | 
| **120-Epoch DICAM + Fine-Tuning** | 0.8642 | 24.6425 | 0.00483 | 2.7063 | 0.5138 | 

---

## 🖼️ Qualitative Results (Visual Comparison)
The following visual comparison demonstrates the network's ability to correct severe color distortions and improve underwater visibility.

*(Left: Degraded Input | Middle: DICAM Enhanced Output | Right: Ground Truth)*

<p align="center">
  <img src="results-comp/results_comparison.png" alt="Underwater Image Enhancement Comparison" width="800">
</p>

---

## 📁 Repository Structure

```text
.
├── EUVP/                           # Core source code and execution scripts
│   ├── Config/                     # Network architecture, loss functions, and configs
│   │   ├── euvp_dataset.py         # EUVP Dataset loader
│   │   ├── euvp_options.py         # Hyperparameters and paths configuration
│   │   ├── misc.py                 # Helper functions
│   │   ├── models.py               # DICAM network architecture definition
│   │   ├── SSIMLoss.py             # Structural Similarity Loss module
│   │   └── vgg.py                  # VGG-19 module for perceptual loss
│   ├── test_euvp.py                # Inference script for generating final restored images
│   ├── train_euvp_charbonier.py    # Training script implementing Charbonnier loss ablation
│   ├── train_euvp.py               # Baseline DICAM training script utilizing MAE
│   ├── train_finetune.py           # Fine-tuning script applying reduced LR and color loss
│   └── validation.py               # Evaluation loop for tracking convergence and validation
├── evaluation.py                   # Global evaluation script computing PSNR, SSIM, UIQM, UCIQE
├── .gitignore                      # Git tracking exclusions
├── Result-Charloss/                # Visualizations of Charbonnier loss and SSIM curves
├── Result-initial/                 # Baseline training loss plots
├── results-comp/                   # Visual comparisons (Input vs. Ground Truth vs. Fine-Tuned)
├── Results-final/                  # Final 120-epoch training loss and SSIM curves
└── Results-finetune/               # Fine-tuning phase optimization curves
```

---

## ⚙️ Usage Instructions

### 1. Environment Setup
The project requires PyTorch and is optimized for CUDA-enabled GPUs.
```bash
git clone [https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git](https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git)
cd YOUR_REPO_NAME/EUVP
pip install torch torchvision opencv-python numpy pytorch-msssim torchsummary tqdm scikit-image
```

### 2. Baseline Training
Train the DICAM model for 120 epochs using the Adam optimizer and cosine annealing scheduling.
```bash
python train_euvp.py
```

### 3. Charbonnier Loss Ablation
Run the experimental study using Charbonnier loss for smoothed convergence.
```bash
python train_euvp_charbonier.py
```

### 4. Fine-Tuning
Fine-tune the best baseline checkpoint to enhance color consistency.
```bash
python train_finetune.py
```

### 5. Testing & Evaluation
Generate enhanced outputs and evaluate against ground truth reference images. Ensure you specify the correct path to your saved checkpoint in the script.
```bash
python test_euvp.py
```

---
