import os
import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from skimage.metrics import structural_similarity, peak_signal_noise_ratio

from Config.models import DICAM
from Config.euvp_options import opt

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# 🔥 PATHS (EDIT THESE)
CHECKPOINT_DIR = opt.checkpoints_dir
VAL_INPUT_DIR = opt.testing_dir_inp   # validation input images
VAL_GT_DIR = opt.testing_dir_gt      # ground truth

# ✅ sort files (IMPORTANT)
input_files = sorted(os.listdir(VAL_INPUT_DIR))
gt_files = sorted(os.listdir(VAL_GT_DIR))

# 🔥 store results
epochs = []
psnr_list = []
ssim_list = []

# 🔍 get all checkpoints
ckpts = sorted(os.listdir(CHECKPOINT_DIR), key=lambda x: int(x.split('_')[1].split('.')[0]))

for ckpt_name in ckpts:

    print(f"\nEvaluating {ckpt_name}")

    # extract epoch number
    epoch = int(ckpt_name.split('_')[1].split('.')[0])
    
    # load model
    model = DICAM().to(device)
    checkpoint = torch.load(os.path.join(CHECKPOINT_DIR, ckpt_name), map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    total_psnr = 0
    total_ssim = 0

    with torch.no_grad():
        for i in tqdm(range(len(input_files))):

            # read input
            inp = cv2.imread(os.path.join(VAL_INPUT_DIR, input_files[i]))
            inp = cv2.resize(inp, (256,256))
            inp = cv2.cvtColor(inp, cv2.COLOR_BGR2RGB).astype("float32") / 255.0

            gt = cv2.imread(os.path.join(VAL_GT_DIR, gt_files[i]))
            gt = cv2.resize(gt, (256,256))
            gt = cv2.cvtColor(gt, cv2.COLOR_BGR2RGB).astype("float32") / 255.0

            # to tensor
            inp_tensor = torch.from_numpy(inp.transpose(2,0,1)).unsqueeze(0).to(device)

            # forward
            output = model(inp_tensor)

            # to numpy
            output = output.squeeze(0).cpu().numpy().transpose(1,2,0)
            output = np.clip(output, 0, 1)

            # metrics
            total_psnr += peak_signal_noise_ratio(gt, output)
            total_ssim += structural_similarity(gt, output, channel_axis=2)

    avg_psnr = total_psnr / len(input_files)
    avg_ssim = total_ssim / len(input_files)

    print(f"Epoch {epoch}: PSNR={avg_psnr:.3f}, SSIM={avg_ssim:.4f}")

    epochs.append(epoch)
    psnr_list.append(avg_psnr)
    ssim_list.append(avg_ssim)

# 📊 PLOT
plt.figure()

plt.plot(epochs, psnr_list, label='PSNR')
plt.plot(epochs, ssim_list, label='SSIM')

plt.xlabel("Epoch")
plt.ylabel("Metric Value")
plt.title("Validation Curve")
plt.legend()

plt.savefig("validation_curve.png")
plt.show()