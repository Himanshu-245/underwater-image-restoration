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

    class CharbonnierLoss(nn.Module):
        def __init__(self, epsilon=1e-6):
            super(CharbonnierLoss, self).__init__()
            self.epsilon = epsilon

        def forward(self, pred, target):
            return torch.mean(torch.sqrt((pred - target) ** 2 + self.epsilon))

    mae_loss = CharbonnierLoss()

    vgg = Vgg19(requires_grad=False).to(device)
    
    def color_loss(pred, target):
        return torch.mean(torch.abs(torch.mean(pred, dim=[2,3]) - torch.mean(target, dim=[2,3])))

    optim_g = optim.Adam(dicam.parameters(), 
                         lr=opt.learning_rate_g, 
                         betas = (opt.beta1, opt.beta2), 
                         weight_decay=opt.wd_g)
    
    
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim_g, T_max=opt.end_epoch)
    
    lambda_ssim  = 0.5
    lambda_vgg   = 0.1
    lambda_color = 0.05

        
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
    
    models_loaded = getLatestCheckpointName()    
    latest_checkpoint_G = models_loaded
    
    print('loading model for DICAM ', latest_checkpoint_G)
    
    if latest_checkpoint_G == None :
        start_epoch = 1
        print('No checkpoints found for DICAM retraining')
    
    else:
        checkpoint_g = torch.load(os.path.join(opt.checkpoints_dir, latest_checkpoint_G))    
        start_epoch = checkpoint_g['epoch'] + 1
        dicam.load_state_dict(checkpoint_g['model_state_dict'])
        optim_g.load_state_dict(checkpoint_g['optimizer_state_dict'])
            
        print('Restoring model from checkpoint ' + str(start_epoch))
    
    dicam.train()

    best_ssim = 0
    patience = 10
    counter = 0

    for epoch in range(start_epoch, opt.end_epoch + 1):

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

            pixel_loss = mae_loss(pred_batch, clean_batch)

            ssim_loss = 1 - ssim(pred_batch, clean_batch, data_range=1, size_average=True)

            clean_vgg_feats = vgg(normalize_batch(clean_batch))
            pred_vgg_feats = vgg(normalize_batch(pred_batch))
            vgg_loss = mae_loss(pred_vgg_feats.relu4_3, clean_vgg_feats.relu4_3)

            c_loss = color_loss(pred_batch, clean_batch)

            total_loss = (
                pixel_loss +
                lambda_ssim * ssim_loss +
                lambda_vgg * vgg_loss +
                lambda_color * c_loss
            )
            
            
            opt.batch_mae_loss = pixel_loss.detach().cpu().item()
            opt.total_mae_loss += opt.batch_mae_loss

            opt.batch_ssim_loss = ssim_loss.detach().cpu().item()
            opt.total_ssim_loss += opt.batch_ssim_loss

            opt.batch_vgg_loss = vgg_loss.detach().cpu().item()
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

                pixel = mae_loss(pred, clean)
                ssim_val = ssim(pred, clean, data_range=1, size_average=True)

                vgg_feat_clean = vgg(normalize_batch(clean))
                vgg_feat_pred = vgg(normalize_batch(pred))
                vgg_val_loss = mae_loss(vgg_feat_pred.relu4_3, vgg_feat_clean.relu4_3)

                c_val_loss = color_loss(pred, clean)

                loss = (
                    pixel +
                    lambda_ssim * (1 - ssim_val) +
                    lambda_vgg * vgg_val_loss +
                    lambda_color * c_val_loss
                )

                val_loss += loss.item()
                val_ssim += ssim_val.item()

        val_loss /= max(1, len(val_loader))
        val_ssim /= max(1, len(val_loader))

        dicam.train()

        print(f"\nValidation Loss: {val_loss:.4f}, SSIM: {val_ssim:.4f}")

        if val_ssim > best_ssim:
            best_ssim = val_ssim
            counter = 0
            torch.save({
                'model_state_dict': dicam.state_dict(),
                'optimizer_state_dict': optim_g.state_dict(),
                'epoch': epoch
            }, "best_model.pth")
            print("Best model saved!")
        else:
            counter += 1

        if counter >= patience:
            print("Early stopping triggered")
            break

        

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