from typing import *
import numpy as np
from tqdm import tqdm
import torch
import time 
import torch.nn as nn
from scipy.spatial.distance import cdist
from medpy import metric
import copy
import torch.nn.functional as F


def compute_feature_distill_loss(teacher_features, student_features, adaptors, layer_names):
    loss = 0.0
    for name in layer_names:
        t_feat = teacher_features[name].permute(0, 3, 1, 2)  # [B, C, H, W]
        s_feat = student_features[name].permute(0, 3, 1, 2)  # [B, C', H, W]
        s_proj = adaptors[name](s_feat)

        loss += F.mse_loss(s_proj, t_feat, reduction='mean')
    return loss/len(layer_names)


def kl_divergence_loss_binary(student_logits, teacher_logits, T=4.0):
    """
    KL Divergence Loss between teacher and student logits for binary segmentation.
    
    Args:
        student_logits: Tensor of shape [B, 1, H, W]
        teacher_logits: Tensor of shape [B, 1, H, W]
        T: temperature scaling factor
        
    Returns:
        Scalar loss value (KLDiv)
    """
    
    def to_2channel(logits):
        probs = torch.sigmoid(logits / T)  # [B, 1, H, W]
        probs = torch.cat([1 - probs, probs], dim=1)  # [B, 2, H, W]
        return probs

    student_probs = to_2channel(student_logits)
    teacher_probs = to_2channel(teacher_logits)

    log_student = torch.log(student_probs.clamp(min=1e-6, max=1.0))
    teacher_probs = teacher_probs.clamp(min=1e-6, max=1.0)

    kl_loss = F.kl_div(log_student, teacher_probs, reduction='mean') * (T ** 2)
    return kl_loss

def calculate_metric_percase(pred, gt):         #red, gt must be binary 0 or 1 with same shape B*H*W 
    tolerance=1.0
    if pred.sum() > 0 and gt.sum()>0:
        dice = metric.binary.dc(pred, gt)
        iou = metric.binary.jc(pred, gt)
        hd95 = metric.binary.hd95(pred, gt)
        pred_points = np.argwhere(pred)
        gt_points = np.argwhere(gt)
        if len(pred_points) > 0 and len(gt_points) > 0:
            distances = cdist(pred_points, gt_points)
            min_distances = np.min(distances, axis=1)
            nsd = np.sum(min_distances < tolerance) / len(min_distances)
        else:
            nsd = 0  # Avoid division by zero
    
    elif pred.sum() > 0 and gt.sum() == 0:
        hd95 = np.nan  # No ground truth to compare to
        nsd = 0  # No meaningful NSD calculation
        dice = 0
        iou = 0
    
    elif pred.sum() == 0 and gt.sum() > 0:
        hd95 = np.nan  # No prediction to compare to
        nsd = 0  # No meaningful NSD calculation
        dice = 0
        iou = 0
    
    else:
        hd95 = 0  # No distance since both are empty
        nsd = 1  # Perfect match when both are empty
        dice = 1
        iou = 1
    
    return dice, hd95, iou, nsd
    
  
def train_one_epoch(unet_teacher_model,
                    vmunet_teacher_model,
                    train_loader,
                    model,
                    criterion, 
                    optimizer, 
                    scheduler,
                    epoch, 
                    step,
                    logger, 
                    config,
                    elapsed_time,
                    writer):
    '''
    train model for one epoch
    '''
    # switch to train mode
    model.train() 

    loss_list = []

    for iter, data in tqdm(enumerate(train_loader), total=len(train_loader)):
        step += iter
        model.zero_grad()
        images, targets, _ = data
        images, targets = images.cuda(non_blocking=True).float(), targets.cuda(non_blocking=True).float()

        start_time = time.time()
        #VM-Unet teacher
        with torch.no_grad(): 
            teacher_logits,teacher_outputs, teacher_features =  vmunet_teacher_model(images) 
            unet_teacher_logits,unet_teacher_outputs, unet_teacher_features =  unet_teacher_model.forward_teach(images)  
        
        #print("Encoder:")
        #for l in encoder_f:
        #    print(l.shape)
        #print("Bottleneck:")
        #print(bottleneck_f.shape)
        #print("Decoder:")
        #for l in decoder_f:
        #    print(l.shape)
        #print("Output:")
        #print(teacher_outputs.shape)
        
        #out = model(images)
        student_logits, out, student_features = model.forward_student(images)                                           #Train pure time
         # Shape: bs x num_classes x H x W
        #print("Encoder:")
        #for l in encoder_f_student:
        #    print(l.shape)
        #print("Bottleneck:")
        #print(bottleneck_f_student.shape)
        #print("Decoder:")
        #for l in decoder_f_student:
        #    print(l.shape)
        #print("Output:")
        #print(out.shape)
        
        end_time = time.time()                                                                      #Train pure time
        elapsed_time['train pure time']=elapsed_time['train pure time']+(end_time-start_time)       #Train time
  
        #Logits Distillation VM-UNET
        kld_loss=kl_divergence_loss_binary(student_logits,teacher_logits)
        fd_loss=compute_feature_distill_loss(teacher_features,student_features,model.feature_adaptors,config.feature_distill_layer)
        
        #Logits Distillation VM-UNET
        kld_loss_unet=kl_divergence_loss_binary(student_logits,unet_teacher_logits)
        
        fd_loss_unet=compute_feature_distill_loss(unet_teacher_features,student_features,model.feature_adaptors_unet,config.feature_distill_layer_unet)
        
        gt_loss = criterion(out, targets)

        loss =  gt_loss + kld_loss + 0.01 * fd_loss + kld_loss_unet + 0.01 * fd_loss_unet
        
        loss.backward() 
        optimizer.step()
        loss_list.append(loss.item())

        now_lr = optimizer.state_dict()['param_groups'][0]['lr']

        writer.add_scalar('loss', loss, global_step=step)

        if iter % config.print_interval == 0:
            log_info = f'train: epoch {epoch}, iter:{iter}, loss: {np.mean(loss_list):.4f}, lr: {now_lr}'
            print(log_info)
            logger.info(log_info)
    scheduler.step() 
    return step, loss



def test_one_epoch(test_loader, model, criterion, logger, config,elapsed_time,visualize):
    """
    Testing for one epoch.
    """
    visualize_name=[]
    visualize_ouput=[]

    model.eval()
    metric_list = []
    loss_list = []
    with torch.no_grad():
        
        for data in tqdm(test_loader):
            img, msk, path = data
            img, msk = (
                img.cuda(non_blocking=True).float(),
                msk.cuda(non_blocking=True).float(),
            )

            start_time = time.time()                                                                        #Test pure time
            out= model(img)
            end_time = time.time()                                                                          #Test pure time
            elapsed_time['test pure time']=elapsed_time['test pure time']+(end_time-start_time)             #Test pure time

            loss = criterion(out, msk)
            loss_list.append(loss.item())

            msk = msk.squeeze(1).cpu().detach().numpy()  # Shape: [B, H, W]
            pred = out.squeeze(1).cpu().detach().numpy() # Shape: [B,H, W]
            
            #store for visualize
            if visualize==True:
                vis=[copy.deepcopy(pred[i]) for i in np.arange(pred.shape[0])]
                visualize_ouput.extend(vis)
                visualize_name.extend(path)

            #Threshold
            msk = np.where(msk>=0.5, 1, 0)
            pred = np.where(pred>=config.threshold, 1, 0)

            dice, hd95,iou,nsd = calculate_metric_percase(pred, msk)
            metric_list.append([dice, hd95,iou,nsd])
                
    metric_list = np.nanmean(np.array(metric_list), axis=0)
    print(f"Evaluation: mean_dice: {metric_list[0]:.4f}, mean_hd95: {metric_list[1]:.4f}, mean_iou: {metric_list[2]:.4f}, mean_nsd: {metric_list[3]:.4f}")
    logger.info(f"Evaluation: mean_dice: {metric_list[0]:.4f}, mean_hd95: {metric_list[1]:.4f}, mean_iou: {metric_list[2]:.4f}, mean_nsd: {metric_list[3]:.4f}")
    
    return visualize_name, visualize_ouput,np.mean(loss_list) 




#AbscessHeNe Dataset dont have val set, so we dont need to run val epoch
""" BACKUP CODE
def val_one_epoch(val_loader, model, criterion, epoch, logger, config,elapsed_time, visualize:bool=False) -> Union[float, Tuple[float, List[str], List[np.ndarray], List[np.ndarray]]]:
    model.eval()
    preds = []
    gts = []
    visualize_name = []
    loss = torch.zeros(1, device="cuda")
    metric_list_per_class = {}
    num_classes = config.num_classes

    stime = time.time()

    with torch.no_grad():
        for data in tqdm(val_loader):
            img, msk, path = data
            img, msk = (
                img.cuda(non_blocking=True).float(),
                msk.cuda(non_blocking=True).float(),
            )

            start_time = time.time()                                                        #Val pure time
            out,out_ds = model(img)
            end_time = time.time()                                                          #Val pure time
            elapsed_time['val pure time']=elapsed_time['val pure time']+(end_time-start_time)         #Val pure time

            # Resize targets to remove channel dimension
            msk = msk.squeeze(1)  # Shape: [B, H, W]

            # loss += criterion(out, msk)
            if config.deep_supervision:
                loss += deep_supervision_loss(out, out_ds, msk, criterion,config.deep_supervision_weight)
            else:
                loss += criterion(out, msk)

            # Store predictions and ground truths
            pred = torch.argmax(out, dim=1).cpu().detach().numpy()  # Shape: [BS,H, W]
            msk = msk.cpu().detach().numpy()  # Shape: [BS,H, W]

            #store for visualize
            if visualize==True:
                preds.append(pred.squeeze())
                gts.append(msk.squeeze())
                visualize_name.extend(path)


            for i in range(1, num_classes):
                gt_class = (msk == i).astype(int)
                pred_class = (pred == i).astype(int)
                dice, hd95, iou, nsd = calculate_metric_percase(pred_class, gt_class)
                if i not in metric_list_per_class:
                    metric_list_per_class[i] = []
                metric_list_per_class[i].append([dice, hd95, iou, nsd])


    metric_list = []
    for i in range(1, num_classes):
        metric_list_per_class[i] = np.array(metric_list_per_class[i])
        # metric_list_per_class[i] = metric_list_per_class[i].sum(axis=0).astype(float) / len(test_loader)
        metric_list_per_class[i] = np.nanmean(metric_list_per_class[i], axis=0)
        metric_list.append([metric_list_per_class[i][0], metric_list_per_class[i][1], metric_list_per_class[i][2], metric_list_per_class[i][3]])
    
    mean_dice = [metric_list[i][0] for i in range(len(metric_list))]  # Mean dice
    mean_hd95 = [metric_list[i][1] for i in range(len(metric_list))]  # Mean hd95

    all_class_mean_dice = np.mean(mean_dice)
    all_class_mean_hd95 = np.mean(mean_hd95)

    # np.nanmean(np.array(metric_list), axis=0)

    for i in range(1, num_classes): 
        print(f"Val epoch: {epoch}; Class {i} mean_dice: {mean_dice[i-1]:.4f}, mean_hd95: {mean_hd95[i-1]:.4f}")
    
    print(f"Val epoch: {epoch}; ALL class: mean_dice: {all_class_mean_dice:.4f}, mean_hd95: {all_class_mean_hd95:.4f}")

    # return mean_dice, mean_hd95
    loss /= len(val_loader)
    if visualize==True:
        return (loss.item(), visualize_name, preds, gts), all_class_mean_dice, all_class_mean_hd95 
    else:
        return loss.item(), all_class_mean_dice, all_class_mean_hd95
"""