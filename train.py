import torch
from torch.utils.data import DataLoader
from dataloader import AbscessHeNe_datasets
from tensorboardX import SummaryWriter
from models.student.student import VMUNet_Stduent
from models.teacher_mamba.vmunet import VMUNet
from models.teacher_cnn.unet import UNet
import time
from engine import *
import os
import sys
from pathlib import Path

from utils import *
from configs.config_setting import setting_config
import argparse
import warnings
warnings.filterwarnings("ignore")

def main(config):
    parser = argparse.ArgumentParser()           
    parser.add_argument('--mode',type=str,default="train",help="Run mode, can be one of these values:train,test (default: 'train')")
    parser.add_argument('--visualize', action='store_true', help="Enable visualization (default: False)")
    args = parser.parse_args()


    print('#----------Creating logger----------#')
    sys.path.append(config.work_dir + '/')
    log_dir = os.path.join(config.work_dir, 'log')
    checkpoint_dir = os.path.join(config.work_dir, 'checkpoints')
    resume_model = os.path.join(checkpoint_dir, 'checkpoint_latest.pth')
    outputs = os.path.join(config.work_dir, 'outputs')
    if not os.path.exists(checkpoint_dir):
        os.makedirs(checkpoint_dir)
    if not os.path.exists(outputs):
        os.makedirs(outputs)

    global logger
    logger = get_logger('train', log_dir)
    global writer
    writer = SummaryWriter(config.work_dir + 'summary')

    log_config_info(config, logger)

    print('#----------GPU init----------#')
    os.environ["CUDA_VISIBLE_DEVICES"] = config.gpu_id
    set_seed(config.seed)
    torch.cuda.empty_cache()

    print('#----------Preparing dataset----------#')
    train_dataset = AbscessHeNe_datasets(config.data_path, config, data='train')
    train_loader = DataLoader(train_dataset,
                                batch_size=config.batch_size, 
                                shuffle=True,
                                pin_memory=True,
                                num_workers=config.num_workers)
    test_dataset = AbscessHeNe_datasets(config.data_path, config, data='test')
    test_loader = DataLoader(test_dataset,
                                batch_size=1,                               #Always set to 1
                                shuffle=False,
                                pin_memory=True, 
                                num_workers=2,
                                #num_workers=config.num_workers,
                                #drop_last=True                 
                                )

    print('#----------Prepareing Model----------#')
    model_cfg = config.model_config
    vnunet_teacher_model_cfg = config.vm_unet_teacher_model_config
    vmunet_teacher_model = VMUNet(
            num_classes=vnunet_teacher_model_cfg['num_classes'],
            input_channels=vnunet_teacher_model_cfg['input_channels'],
            depths=vnunet_teacher_model_cfg['depths'],
            depths_decoder=vnunet_teacher_model_cfg['depths_decoder'],
            drop_path_rate=vnunet_teacher_model_cfg['drop_path_rate'],
            load_ckpt_path=vnunet_teacher_model_cfg['load_ckpt_path'],
        ).cuda()
    
    unet_teacher_model_cfg = config.unet_teacher_model_config
    unet_teacher_model = UNet(
            n_channels=unet_teacher_model_cfg['input_channels'],
            n_classes=unet_teacher_model_cfg['num_classes']
        ).cuda()

    print("VM-UNET Teacher Model:")
    cal_params_flops(vmunet_teacher_model, config.input_size_h,config.input_size_w, logger)

    #print("UNET Teacher Model:")
    cal_params_flops(unet_teacher_model, config.input_size_h,config.input_size_w, logger)

    if config.network == 'student':
        model = VMUNet_Stduent(
            num_classes=model_cfg['num_classes'],
            input_channels=model_cfg['input_channels'],
        )



    else: raise Exception('network in not right!')
    model = model.cuda()

    print("Student Model:")
    cal_params_flops(model, config.input_size_h,config.input_size_w, logger)

    print('#----------Prepareing loss, opt, sch and amp----------#')
    criterion = config.criterion
    optimizer = get_optimizer(config, model)
    scheduler = get_scheduler(config, optimizer)

    print('#----------Set other params----------#')
    min_loss = 999
    start_epoch = 1
    min_epoch = 1

    elapsed_time={
        "train time":0.0,                             
        "train pure time":0.0,                                               
        "test time":0.0,
        "test pure time":0.0,
        "test time-fps":0.0,
        "test pure time-fps":0.0,
    }

    if args.mode=="train":

        #Load VM-UNet teacher
        vm_unet_teacher_best_weight = torch.load(vnunet_teacher_model_cfg['teacher_weight'], map_location=torch.device('cpu'))
        vmunet_teacher_model.load_state_dict(vm_unet_teacher_best_weight)
        vmunet_teacher_model.eval()  # Chuyển sang chế độ eval (bắt buộc nếu dùng BatchNorm, Dropout)

        #Load VM-UNet teacher
        unet_teacher_best_weight = torch.load(unet_teacher_model_cfg['teacher_weight'], map_location=torch.device('cpu'))
        unet_teacher_model.load_state_dict(unet_teacher_best_weight)
        unet_teacher_model.eval()  # Chuyển sang chế độ eval (bắt buộc nếu dùng BatchNorm, Dropout)

        # Đóng băng toàn bộ tham số
        for param in vmunet_teacher_model.parameters():
            param.requires_grad = False



        if os.path.exists(resume_model):
            print('#----------Resume Model and Other params----------#')
            checkpoint = torch.load(resume_model, map_location=torch.device('cpu'))
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            saved_epoch = checkpoint['epoch']
            start_epoch += saved_epoch
            loss = checkpoint['loss']


            log_info = f'resuming model from {resume_model}. resume_epoch: {saved_epoch}, loss: {loss:.4f}'
            logger.info(log_info)


        step = 0
        print('#----------Training----------#')
        for epoch in range(start_epoch, config.epochs + 1):
            
            torch.cuda.empty_cache()
            start_time = time.time()                                                        #Train time
            step,train_loss = train_one_epoch(unet_teacher_model, vmunet_teacher_model,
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
                writer
            )
            end_time = time.time()                                                          #Train time
            elapsed_time['train time']=elapsed_time['train time']+(end_time-start_time)     #Train time

            #Save weight each 100 epoch
            if epoch%50 == 0:
                torch.save(model.state_dict(), os.path.join(checkpoint_dir, f'model_weight_{epoch}.pth'))
            #Save weight last model for test
            torch.save(model.state_dict(), os.path.join(checkpoint_dir, 'model_weight_latest.pth'))
            #Save checkpoint for resuming
            torch.save(
                {
                    'epoch': epoch,
                    'loss': train_loss,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                }, os.path.join(checkpoint_dir, 'checkpoint_latest.pth')) 
        
        #After completing training, perform testing
        
    elif args.mode == "test":
        model_weight_path=os.path.join(checkpoint_dir, config.model_weight_test_name)
        
        if os.path.exists(model_weight_path):
            print('#----------Testing----------#')
            best_weight = torch.load(model_weight_path, map_location=torch.device('cpu'))
            model.load_state_dict(best_weight)
            
            start_time = time.time()                                                                        #Test time
            visualize_name, visualize_ouput,_ = test_one_epoch(
                    test_loader,
                    model,
                    criterion,
                    logger,
                    config,
                    elapsed_time,
                    args.visualize
                )
            end_time = time.time()                                                                          #Test time
            
            #Visualize output
            if args.visualize == True:
                #Save the mask output to ./results/outputs directory
                visualize_dir_path=os.path.join(config.work_dir,"outputs")
                print(f"Visualize: saving ouput in {visualize_dir_path}")
                folder_path = Path(visualize_dir_path)
                folder_path.mkdir(parents=True, exist_ok=True)
                #Get name without extension
                visualize_name_file=[ os.path.splitext(os.path.basename(p))[0] for p in visualize_name]
                assert len(visualize_ouput)==len(visualize_name_file)
                for index in np.arange(len(visualize_ouput)):
                    mask_output=visualize_ouput[index]
                    save_path=f"{folder_path}/{visualize_name_file[index]}.png"
                    image_path=visualize_name[index]
                    visualize_mask(mask_output, save_path,image_path,config.threshold_visualize)


            elapsed_time['test time']=elapsed_time['test time']+(end_time-start_time)                       #Test time
            elapsed_time['test time-fps']=test_dataset.__len__()/elapsed_time['test time']                  #Test time fps
            elapsed_time['test pure time-fps']=test_dataset.__len__()/elapsed_time['test pure time']    #Test pure time fps
             
    else:
        raise ValueError("The argument 'mode' is invalid!")
    
    print('#----------Time Summary----------#')
    print(f"Train time only:{elapsed_time['train time']} seconds.")
    print(f"Train pure time only:{elapsed_time['train pure time']} seconds.")
    print(f"Test time:{elapsed_time['test time']} seconds ({elapsed_time['test time-fps']} fps).")
    print(f"Test pure time:{elapsed_time['test pure time']} seconds ({elapsed_time['test pure time-fps']} fps).")
    logger.info('#----------Time Summary----------#')
    logger.info(f"Train time only:{elapsed_time['train time']} seconds.")
    logger.info(f"Train pure time only:{elapsed_time['train pure time']} seconds.")
    logger.info(f"Test time:{elapsed_time['test time']} seconds ({elapsed_time['test time-fps']} fps).")
    logger.info(f"Test pure time:{elapsed_time['test pure time']} seconds ({elapsed_time['test pure time-fps']} fps).")

if __name__ == '__main__':
    config = setting_config
    main(config)
