import argparse
import cv2
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import Config.euvp_dataset as dataset
from Config.vgg import *
from torch.utils.data import Dataset, DataLoader
from torch.autograd import Variable
from Config.euvp_options import opt, device
from Config.models import *
from Config.misc import *
import re
import sys
from torchsummary import summary
from numba import cuda
from pytorch_msssim import ssim
from torch.utils.data import random_split

def get_lr(optimizer):
    for param_group in optimizer.param_groups:
        return param_group['lr']


if __name__ == '__main__':
    
    train_loss_list = []
    val_loss_list = []
    train_ssim_list = []
    val_ssim_list = []
        
    dicam = DICAM()
    dicam.to(device)
    
    print("Using device:", device)
    
    summary(dicam,input_size=(3,256,256))


    mae_loss = nn.L1Loss()

    vgg = Vgg19(requires_grad=False).to(device)
    vgg.eval()

    for param in vgg.parameters():
        param.requires_grad = False


    def color_stats_loss(pred, target):
        pred_mean = torch.mean(pred, dim=[2, 3])
        target_mean = torch.mean(target, dim=[2, 3])

        pred_std = torch.std(pred, dim=[2, 3])
        target_std = torch.std(target, dim=[2, 3])

        mean_loss = F.l1_loss(pred_mean, target_mean)
        std_loss = F.l1_loss(pred_std, target_std)

        return mean_loss + std_loss

    
    optim_g = optim.Adam(dicam.parameters(), 
                         lr=1e-5, 
                         betas = (opt.beta1, opt.beta2), 
                         weight_decay=opt.wd_g)
    
    
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim_g, T_max=opt.end_epoch)
    
    

        
    # dataset = dataset.Dataset_Load(hazy_path=opt.hazydir, 
    #                                clean_path=opt.cleandir, 
    #                                transform=dataset.ToTensor()
    #                                )

    # dataloader = DataLoader(dataset, batch_size=opt.batch_size,num_workers=5, pin_memory=1, shuffle=True)
    dataset = dataset.Dataset_Load(
        data_path=opt.data_path,
        transform=dataset.ToTensor()
    )

    train_size = int(0.8 * dataset.len)
    val_size = dataset.len - train_size

    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=opt.batch_size, shuffle=True, num_workers=8, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=opt.batch_size, shuffle=False, num_workers=8, pin_memory=True)
    
    batches = len(train_loader)
    
    
    print("Using path:", opt.data_path)
    print("Dataset length (before loader):", dataset.len)
    
    
    
    #dataloader = DataLoader(dataset, batch_size=opt.batch_size, shuffle=True, num_workers=32, pin_memory=True)
    if not os.path.exists(opt.checkpoints_dir):
        os.makedirs(opt.checkpoints_dir)
    
    checkpoint = torch.load(os.path.join(opt.checkpoints_dir, "best_model.pth"))
    dicam.load_state_dict(checkpoint['model_state_dict'])
    print("Loaded best baseline model")
    start_epoch = 1
    
    dicam.train()

    best_ssim = -1


    for epoch in range(start_epoch, 20 + 1):

        opt.total_mae_loss = 0.0
        opt.total_vgg_loss = 0.0
        opt.total_loss = 0.0
        opt.total_ssim_loss = 0.0
    
        for i_batch, sample_batched in enumerate(train_loader):

            hazy_batch = sample_batched['hazy']
            clean_batch = sample_batched['clean']

            hazy_batch = hazy_batch.to(device)
            clean_batch = clean_batch.to(device)

            
            pred_batch = dicam(hazy_batch)

            batch_mae_loss = opt.lambda_mae * mae_loss(pred_batch, clean_batch)

            batch_ssim_loss = 1 - ssim(pred_batch, clean_batch, data_range=1, size_average=True)

            clean_vgg_feats = vgg(normalize_batch(clean_batch))
            pred_vgg_feats = vgg(normalize_batch(pred_batch))

            batch_vgg_loss = opt.lambda_vgg * mae_loss(
                pred_vgg_feats.relu4_3,
                clean_vgg_feats.relu4_3
            )

            total_loss = (
                batch_mae_loss
                + batch_ssim_loss
                + batch_vgg_loss
                + 0.005 * color_stats_loss(pred_batch, clean_batch)
            )
            
            
            opt.batch_mae_loss = batch_mae_loss.detach().cpu().item()
            opt.total_mae_loss += opt.batch_mae_loss

            opt.batch_ssim_loss = batch_ssim_loss.detach().cpu().item()
            opt.total_ssim_loss += opt.batch_ssim_loss

            opt.batch_vgg_loss = batch_vgg_loss.detach().cpu().item()
            opt.total_vgg_loss += opt.batch_vgg_loss

            opt.batch_loss = total_loss.detach().cpu().item()
            opt.total_loss += opt.batch_loss
            
            optim_g.zero_grad()
            total_loss.backward()
            optim_g.step()

            print('\r Epoch : ' + str(epoch) + ' | (' + str(i_batch+1) + '/' + str(batches) + ') | l_pixel: ' + str(opt.batch_mae_loss) + ' | l_ssim: ' + str(1-opt.batch_ssim_loss)+ ' | l_vgg: ' + str(opt.batch_vgg_loss), end='', flush=True)

        
        dicam.eval()
        val_loss = 0
        val_ssim = 0

        with torch.no_grad():
            for val_batch in val_loader:
                hazy = val_batch['hazy'].to(device)
                clean = val_batch['clean'].to(device)

                pred = dicam(hazy)

                batch_mae_loss = opt.lambda_mae * mae_loss(pred, clean)

                ssim_val = ssim(pred, clean, data_range=1, size_average=True)

                batch_ssim_loss = 1 - ssim_val

                vgg_feat_clean = vgg(normalize_batch(clean))
                vgg_feat_pred = vgg(normalize_batch(pred))

                batch_vgg_loss = opt.lambda_vgg * mae_loss(
                    vgg_feat_pred.relu4_3,
                    vgg_feat_clean.relu4_3
                )

                loss = (
                    batch_mae_loss
                    + batch_ssim_loss
                    + batch_vgg_loss
                    + 0.005 * color_stats_loss(pred, clean)
                )

                val_loss += loss.item()
                val_ssim += ssim_val.item()

        val_loss /= max(1, len(val_loader))
        val_ssim /= max(1, len(val_loader))
        

        dicam.train()

        print(f"\nValidation Loss: {val_loss:.4f}, SSIM: {val_ssim:.4f}")


        if val_ssim > best_ssim:
            best_ssim = val_ssim
            torch.save({
                'model_state_dict': dicam.state_dict(),
                'optimizer_state_dict': optim_g.state_dict(),
                'epoch': epoch
            }, os.path.join(opt.checkpoints_dir, "best_model.pth"))
            print("Best model saved!")

        


        print('\n\nFinished ep. %d, lr = %.6f, mean_mae = %.6f, mean_ssim = %.6f, mean_vgg = %.6f' % (epoch, get_lr(optim_g), (opt.total_mae_loss / batches),1- (opt.total_ssim_loss / batches), opt.total_vgg_loss / batches))
    
    
        train_loss_list.append(opt.total_loss / batches)
        train_ssim_list.append(1 - (opt.total_ssim_loss / batches))

        val_loss_list.append(val_loss)
        val_ssim_list.append(val_ssim)


        torch.save({'epoch':epoch, 
                    'model_state_dict':dicam.state_dict(), 
                    'optimizer_state_dict':optim_g.state_dict(), 
                    'mae_loss':opt.total_mae_loss,
                    'ssim_loss':opt.total_ssim_loss, 
                    'vgg_loss':opt.total_vgg_loss, 
                    'opt':opt,
                    'total_loss':opt.total_loss}, os.path.join(opt.checkpoints_dir, 'DICAM_' + str(epoch) + '.pt'))
        
        
        scheduler.step()


        

    import matplotlib.pyplot as plt

    plt.figure()
    plt.plot(train_loss_list, label='Train Loss')
    plt.plot(val_loss_list, label='Val Loss')
    plt.legend()
    plt.savefig('loss_curve.png')

    plt.figure()
    plt.plot(train_ssim_list, label='Train SSIM')
    plt.plot(val_ssim_list, label='Val SSIM')
    plt.legend()
    plt.savefig('ssim_curve.png')