from skimage.metrics import structural_similarity, peak_signal_noise_ratio, mean_squared_error
import numpy as np
import cv2
import os
from uiqm import *

# 🔥 SET PATHS
gt_addrr = "Data/EUVP/test_samples/GTr/"
addrr = "Results-finetune/EUVP_DICAM/"

SSIM_results = []
PSNR_results = []
MSE_results = []
uiqm_scores = []
uciqe_scores = []

gen_files = sorted([f for f in os.listdir(addrr) if f.endswith(('.jpg'))])
gt_files  = sorted([f for f in os.listdir(gt_addrr) if f.endswith(('.jpg'))])

print("Generated:", len(gen_files))
print("GT:", len(gt_files))

for i in range(len(gen_files)):

    print(i)

    gen_path = os.path.join(addrr, gen_files[i])
    gt_path  = os.path.join(gt_addrr, gt_files[i])

    gen_img = cv2.imread(gen_path)
    gt_img  = cv2.imread(gt_path)

    if gen_img is None or gt_img is None:
        print("❌ Skipping:", gen_path)
        continue

    gen = cv2.cvtColor(gen_img, cv2.COLOR_BGR2RGB).astype("float32")
    gt  = cv2.cvtColor(gt_img, cv2.COLOR_BGR2RGB).astype("float32")

    gen_norm = gen / 255.0
    gt_norm  = gt / 255.0

    uiqm_scores.append(getUIQM(gen_norm))
    uciqe_scores.append(getUCIQE(gen_norm))

    PSNR_results.append(peak_signal_noise_ratio(gt_norm, gen_norm, data_range=1.0))
    SSIM_results.append(structural_similarity(gt_norm, gen_norm, channel_axis=2, data_range=1.0))
    MSE_results.append(mean_squared_error(gt_norm, gen_norm))

# 🔥 FINAL RESULTS
print("\n===== FINAL RESULTS =====")
print("SSIM:", np.mean(SSIM_results))
print("PSNR:", np.mean(PSNR_results))
print("MSE:", np.mean(MSE_results))
print("UIQM:", np.mean(uiqm_scores))
print("UCIQE:", np.mean(uciqe_scores))