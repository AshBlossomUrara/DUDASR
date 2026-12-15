import time
import torch
import numpy as np
import torch.nn as nn
from importlib import import_module

import random
import torch.nn.functional as F
import torchvision

from data_loss import get_data_loss, FilterHigh

from PIL import ImageFile

import lpips #hsl
#from utils import util #hsl

import sys   
sys.path.append("/home/guoqingbei/data/exports/hsl/USR-hsl-copy/DSN")
from SimCLR.nt_xent import NT_Xent #hsl

from bicubic_pytorch import core

ImageFile.LOAD_TRUNCATED_IMAGES = True

#hsl--------------------------------------------------------------------------------------------------------------------------------------
class DatasetFromFolder_hsl(torch.utils.data.Dataset):  #hsl
    def __init__(self, patch_size=200, upscale_factor=4, data_augmentation=True, transform=None):
        super(DatasetFromFolder_hsl, self).__init__()
        #self.hr_image_filenames = [join(HR_dir, x) for x in listdir(HR_dir) if is_image_file(x)]
        #self.args = args
        self.patch_size = patch_size
        self.upscale_factor = int(upscale_factor)
        self.transform = transform
        self.data_augmentation = data_augmentation

        #self.degrade = util.SRMDPreprocessing(
        #    self.upscale_factor,
        #    kernel_size=21,
        #   blur_type='aniso_gaussian',
        #    sig_min=0.2,
        #    sig_max=4.0,
        #    lambda_min=0.2,
        #    lambda_max=4.0,
        #    noise=25
        #)

    def load_img(self, filepath):
        img = imageio.imread(filepath)
        # img = Image.open(filepath).convert('RGB')
        # y, _, _ = img.split()
        return img
    
    def get_patch(self, img, patch_size=48, scale=1): #Numpy
        #th, tw = img.shape[:2]  ## HR image
        th, tw = img.shape[1:3] #hsl
        tp = round(scale * patch_size)
        #print(th,tw,tp) hsl
        tx = random.randrange(0, (tw-tp))
        ty = random.randrange(0, (th-tp))
    
        #return img[ty:ty + tp, tx:tx + tp, :] ##HWC
        return img[:, ty:ty + tp, tx:tx + tp, :] ##BHWC
    
    def augment(self, img, hflip=True, rot=True): #Numpy
        hflip = hflip and random.random() < 0.5
        vflip = rot and random.random() < 0.5
        rot90 = rot and random.random() < 0.5
    
        if hflip:
            #img = img[:, ::-1, :] #HWC
            img = img[:, :, ::-1, :] #BHWC
            #img = torch.flip(img, dims=[3])#CHW
        if vflip:
            #img = img[::-1, :, :]
            img = img[:, ::-1, :, :]
            #img = torch.flip(img, dims=[2]) #hsl
        if rot90:
            #img = img.transpose(1, 0, 2)
            img = img.transpose(0, 2, 1, 3)
            #img = img.transpose(2, 3) #hsl
    
        return img
    
    def np2Tensor(self, img, rgb_range=255):
        #np_transpose = np.ascontiguousarray(img.transpose((2, 0, 1))) #HWC
        #np_transpose = np.ascontiguousarray(img.transpose((0, 3, 1, 2))) #BHWC
        np_transpose = img.transpose((0, 3, 1, 2)).copy() #BHWC
        tensor = torch.from_numpy(np_transpose).float()
        tensor.mul_(rgb_range / 255)
    
        return tensor
    
    def get_aug_patch(self, target):
        #target = self.load_img(self.hr_image_filenames[index])  #read image:[600 600 3]
        
        patch_i = self.get_patch(target, self.patch_size)  # patch, numpy:[h w 3]
        patch_j = self.get_patch(target, self.patch_size)
        #print(type(patch_i))
        #print(patch_i.shape)
        
        if self.data_augmentation:  
            patch_i = self.augment(patch_i)
            patch_j = self.augment(patch_j)
        #print(type(patch_i))
        #print(patch_i.shape)
        
        patch_i = self.np2Tensor(patch_i).cuda()
        patch_j = self.np2Tensor(patch_j).cuda()
        #patch_i = torch.from_numpy(numpy_array).permute(0, 3, 1, 2) hsl

        #patch_i = self.np2Tensor(patch_i).unsqueeze(0).cuda()  # (h w 3)numpy image->tensor[1, 2, 3, h, w](rgbrange = 255)
        #patch_j = self.np2Tensor(patch_j).unsqueeze(0).cuda()  # [1, 3, h, w]
        #patch_i_j = torch.stack([patch_i, patch_j], dim=1)  # [1, 2, 3, h, w]

        #input_d_i_j, bkernel = self.degrade(patch_i_j, random=True)  # degradation

        #input_d_i = input_d_i_j[:, 0, :, :, :].squeeze(0)
        #input_d_j = input_d_i_j[:, 1, :, :, :].squeeze(0)  # [3 h w]

        #patch_i_gt = patch_i.squeeze(0)
        #patch_j_gt = patch_j.squeeze(0)  # [3 H W]

        # if self.transform:  # depend on you
        #     input_i, input_j = self.transform(input_d)

        return patch_i, patch_j #hsl
        #return patch_i_gt, patch_j_gt, input_d_i, input_d_j

    #def __len__(self):
    #    return len(self.hr_image_filenames)


def guassian_kernel(source, target, kernel_mul=2.0, kernel_num=5, fix_sigma=None):
    n_samples = int(source.size()[0])+int(target.size()[0])
    total = torch.cat([source, target], dim=0)
    total0 = total.unsqueeze(0).expand(int(total.size(0)), int(total.size(0)), int(total.size(1)))
    total1 = total.unsqueeze(1).expand(int(total.size(0)), int(total.size(0)), int(total.size(1)))
    L2_distance = ((total0-total1)**2).sum(2)
    if fix_sigma:
        bandwidth = fix_sigma
    else:
        bandwidth = torch.sum(L2_distance.data) / (n_samples**2-n_samples)
    bandwidth /= kernel_mul ** (kernel_num // 2)
    bandwidth_list = [bandwidth * (kernel_mul**i) for i in range(kernel_num)]
    kernel_val = [torch.exp(-L2_distance / bandwidth_temp) for bandwidth_temp in bandwidth_list]
    return sum(kernel_val)#/len(kernel_val)

def mmd_loss(source, target, kernel_mul=2.0, kernel_num=5, fix_sigma=None):
    source = source.view(source.size(0), -1)#hsl
    target = target.view(target.size(0), -1)#hsl
    batch_size = int(source.size()[0])
    kernels = guassian_kernel(source, target, kernel_mul=kernel_mul, kernel_num=kernel_num, fix_sigma=fix_sigma)
    XX = kernels[:batch_size, :batch_size]
    YY = kernels[batch_size:, batch_size:]
    XY = kernels[:batch_size, batch_size:]
    YX = kernels[batch_size:, :batch_size]
    loss = torch.mean(XX + YY - XY -YX)
    return loss

#hsl--------------------------------------------------------------------------------------------------------------------------------------
class AdaptiveDownsamplingModel(nn.Module):
    def __init__(self, args):
        super(AdaptiveDownsamplingModel, self).__init__()

        self.args = args
        self.gpu = args.gpu
        self.data_loss_type = args.data_loss_type  # data loss option

        gen_module = import_module('generator.' + args.gen_model.lower())
        self.gen = gen_module.make_model(args)
        self.gen.cuda(args.gpu)

        if self.args.perceptual_loss == 'VGG19':
            self.l1_vgg19 = PerceptualLossVGG19().cuda(self.args.gpu)
        elif self.args.perceptual_loss == 'VGG19_Per':
            self.l1_vgg19_per = PerceptualLossVGG19_Per().cuda(self.args.gpu)

        if self.args.phase == 'train':
            dis_module = import_module('discriminator.' + args.dis_model.lower())
            self.dis = dis_module.make_model(args)  # discriminators
            self.dis.cuda(args.gpu)

            self.gen_opt = torch.optim.Adam(self.gen.parameters(), lr=args.lr_down, betas=(0.9, 0.999))
            self.dis_opt = torch.optim.Adam(self.dis.parameters(), lr=args.lr_down, betas=(0.9, 0.999))

            self.gen_sch = torch.optim.lr_scheduler.MultiStepLR(self.gen_opt, args.milestones, gamma=0.5)
            self.dis_sch = torch.optim.lr_scheduler.MultiStepLR(self.dis_opt, args.milestones, gamma=0.5)

            print('Data loss type : ', args.data_loss_type)

    @staticmethod
    def regression_loss(x, y):
        x = F.normalize(x, dim=1)
        y = F.normalize(y, dim=1)
        return 2 - 2 * (x * y).sum(dim=-1)

    ## update images to generator
    def update_img(self, img_s, img_t=None):
        real_gt = img_s
        if img_t is not None:
            real_lq = img_t

            if self.args.variance > 0:
                lq_var = torch.var(img_t, dim=(1, 2, 3)) * 255 * 255
                lq_var_np = lq_var.numpy()
                gt_var = torch.var(img_s, dim=(1, 2, 3)) * 255 * 255
                gt_var_np = gt_var.numpy()

                lq_gt_pair_list = []
                for i in range(len(lq_var_np)):
                    for j in range(len(gt_var_np)):
                        if abs(lq_var_np[i] - gt_var_np[j]) < self.args.variance:
                            lq_gt_pair_list.append([i, j])
                if len(lq_gt_pair_list) < self.args.variance_batch_size:
                    print(len(lq_gt_pair_list))
                while len(lq_gt_pair_list) < self.args.variance_batch_size:
                    i = np.random.randint(low=0, high=self.args.batch_size - 1)
                    j = np.random.randint(low=0, high=self.args.batch_size - 1)
                    lq_gt_pair_list.append([i, j])

                lq_list, gt_list = [], []
                lq_gt_pair_idx = np.random.randint(low=0, high=len(lq_gt_pair_list) - 1,
                                                    size=self.args.variance_batch_size)
                for idx in lq_gt_pair_idx:
                    lq_gt_pair = lq_gt_pair_list[idx]
                    lq_np, gt_np = img_t[lq_gt_pair[0], :, :, :].numpy(), img_s[lq_gt_pair[1], :, :, :].numpy()
                    lq_list.append(lq_np), gt_list.append(gt_np)

                real_lq = torch.tensor(lq_list)
                real_gt = torch.tensor(gt_list)

            self.img_t = real_lq.cuda(self.args.gpu).detach()

        self.img_s = real_gt.cuda(self.args.gpu).detach()


        self.loss_dis = 0
        self.loss_gen = 0
        self.loss_data = 0
        self.loss_ntx = 0 #hsl
        self.loss_lpips = 0  #hsl
        self.loss_mmd = 0 #hsl

    ## generating LR iamges
    def generate_LR(self):
        if self.args.use_contrastive_loss and self.img_s.size()[0] > 1:
            self.img_gen, self.contract = self.gen(self.img_s, self.img_t)
        else:
            self.img_gen = self.gen(self.img_s)
        
        #print("len(self.img_gen):",len(self.img_gen)) #hsl
        if isinstance(self.img_gen,list):
            if len(self.img_gen) >= 3: #hsl edit. ==3
                self.per_var = self.img_gen[2]
                #print(666666666666666)
            self.mlp_i = self.img_gen[3] #hsl
            self.mlp_j = self.img_gen[4] #hsl
            #self.img_patch_i = self.img_gen[5]#hsl
            #self.img_patch_j = self.img_gen[6]#hsl
            self.var_i = self.img_gen[5] #hsl
            self.var_j = self.img_gen[6] #hsl
            self.per_var_i = self.img_gen[7] #hsl
            self.per_var_j = self.img_gen[8] #hsl
            
            self.img_var = self.img_gen[1]
            self.img_gen = self.img_gen[0]

        else:
            self.img_var = None
            self.per_var = None
            
        #print("\n")
        #print("self.mlp_i:",self.mlp_i.size())
        #print("self.mlp_j:",self.mlp_j.size())
        #print("gen_module:",self.gen)
        #print("\n")
            
    #hsl------------------------------------------------------------------
    def generate_patchi_LR(self):  #hsl has drop now!!!
        
        #print("img_s:",self.img_s.size())
    
        #images_list = self.get_outputs() #[img_s, img_gen, img_var, per_var]
        #patch_dataset = DatasetFromFolder_hsl()
        #img_s_hsl = images_list[0] #Tensor
        #img_s_hsl = self.img_s #Tensor
        #img_s_hsl = img_s_hsl.detach().cpu().numpy().transpose(0, 2, 3, 1) #Numpy
        
        #img_patch_i, img_patch_j = patch_dataset.get_aug_patch(img_s_hsl)
        
        
        
        #print("images_list[0]:",images_list[0].size())
        #print("\n")
        #print("img_patch_i:",img_patch_i.size())
        #print("img_patch_j:",img_patch_j.size())
        #print("\n")
        
        #self.img_gen_patch_i = self.gen(self.img_patch_i)
        #self.img_gen_patch_j = self.gen(self.img_patch_j)
        
        self.img_gen_patch_i = self.gen.block_input(self.img_patch_i)
        for res_block in self.gen.res_blocks:
            self.img_gen_patch_i = res_block(self.img_gen_patch_i)
        if self.gen.down_sample:
            self.img_gen_patch_i = self.gen.down_sample(self.img_gen_patch_i)
        self.img_var_i = self.gen.var(self.img_gen_patch_i)
        self.per_var_i = self.gen.per_var(self.img_gen_patch_i)
        

        #if isinstance(self.img_gen_patch_i,list):
        #    if len(self.img_gen_patch_i) >= 3:
        #       self.per_var_i = self.img_gen_patch_i[2]
        #    self.img_var_i = self.img_gen_patch_i[1]
            #self.img_gen_i = self.img_gen_patch_i[0]
        #else:
        #    self.img_var_i = None
        #    self.per_var_i = None
            
        #if isinstance(self.img_gen_patch_j,list):
        #    if len(self.img_gen_patch_j) >= 3:
        #        self.per_var_j = self.img_gen_patch_j[2]
        #    self.img_var_j = self.img_gen_patch_j[1]
            #self.img_gen_j = self.img_gen_patch_j[0]
        #else:
        #    self.img_var_j = None
        #    self.per_var_j = None
            
        #print("\n")
        #print("img_var_j:",self.img_var_j.size())
        #print("per_var_j:",self.per_var_j.size())
        #print("\n")
        
    def generate_patchj_LR(self): #hsl has drop now!!!
        self.img_gen_patch_j = self.gen.block_input(self.img_patch_j)
        for res_block in self.gen.res_blocks:
            self.img_gen_patch_j = res_block(self.img_gen_patch_j)
        if self.gen.down_sample:
            self.img_gen_patch_j = self.gen.down_sample(self.img_gen_patch_j)
        self.img_var_j = self.gen.var(self.img_gen_patch_j)
        self.per_var_j = self.gen.per_var(self.img_gen_patch_j)
    #hsl------------------------------------------------------------------
        

    ## update discriminator D
    def update_D(self):
        self.dis_opt.zero_grad()

        if self.data_loss_type == 'kl_gau_bic':
            filter = FilterHigh(recursions=1, stride=1, kernel_size=self.args.kernel_size, include_pad=False,
                                gaussian=True).cuda(self.args.gpu)
            img_t = filter(self.img_t)
            img_gen = filter(self.img_gen)
        else:
            img_t = self.img_t
            img_gen = self.img_gen

        loss_D, fake_score, real_score = self.backward_D_gan(self.dis, img_t, img_gen)

        self.loss_dis = loss_D.item()

        self.fake_score = fake_score.mean().data.item()
        self.real_score = real_score.mean().data.item()

        self.dis_opt.step()

    ## update generator G
    def update_G(self):
        self.gen_opt.zero_grad()

        if self.data_loss_type == 'kl_gau_bic':
            filter = FilterHigh(recursions=1, stride=1, kernel_size=self.args.kernel_size, include_pad=False, gaussian=True).cuda(self.args.gpu)
            img_gen = filter(self.img_gen)
        else:
            img_gen = self.img_gen

        loss_gan = self.backward_G_gan(img_gen, self.dis) * self.args.gan_ratio #hsl GANLoss. weight=50
        if self.img_var is None:
            loss_data = get_data_loss(self.img_s, self.img_gen, self.data_loss_type, self.args) * self.args.data_ratio
        else:
            loss_data = get_data_loss(self.img_s, self.img_gen, self.data_loss_type, self.args,
                                      var=self.img_var) * self.args.data_ratio
        loss_G = loss_gan + loss_data #hsl KL Loss. weight=100.

        if self.args.use_contrastive_loss:
            loss_con = self.regression_loss(self.contract[0], self.contract[1])
            if self.args.use_contrastive_loss == 2:
                loss_con += self.regression_loss(self.contract[2], self.contract[3])
            loss_con = loss_con.mean() * self.args.con_ratio
            loss_G += loss_con.mean() #hsl Con Loss. Train is not. 

        #if self.args.perceptual_loss == 'VGG19':
        #    loss_per = self.l1_vgg19(self.img_gen,
        #                             core.imresize(self.img_s, scale=1 / int(self.args.scale))) * self.args.per_ratio
        #    loss_G += loss_per
        #elif self.args.perceptual_loss == 'VGG19_Per':
        #    loss_per = self.l1_vgg19_per(self.img_gen,
        #                             core.imresize(self.img_s, scale=1 / int(self.args.scale)), self.per_var) * self.args.per_ratio
        #    loss_G += loss_per #hsl KL_per Loss. weight=1.
        
        #hsl -----------------------------------------------------------------------------------------------------------------------

        nt_xent = NT_Xent(batch_size=self.args.batch_size, temperature=0.1)
        #weight_ntx = 2
        #loss_ntx = nt_xent(self.img_var_i, self.img_var_j, self.per_var_i, self.per_var_j) * weight_ntx
        loss_ntx = nt_xent(self.mlp_i, self.mlp_j, self.var_i, self.var_j, self.per_var_i, self.per_var_j) * self.args.ntx_ratio
        loss_G += loss_ntx #hsl Duibi Loss. weight=2
        
        Cal_lpips = lpips.LPIPS(net='alex', verbose=False).cuda()
        loss_lpips = Cal_lpips(core.imresize(self.img_s, scale=1 / int(self.args.scale)), self.img_gen) * self.args.per_ratio
        loss_lpips = loss_lpips.mean()
        loss_G += loss_lpips #hsl LPIPS Loss. weight=2
        
        
        loss_mmd = mmd_loss(self.img_gen, self.img_t) * self.args.mmd_ratio
        loss_G += loss_mmd #hsl mmd Loss
        
        #print("\n")
        #print("loss_per:",loss_per)
        #print("loss_lpips:",loss_lpips) 
        #print("loss_kl:",loss_data) 
        #print("loss_gan:",loss_gan) 
        #print("loss_ntx:",loss_ntx) 
        #print("\n")
        #hsl -------------------------------------------------------------------------------------------------------------------------
        loss_G.backward()  # retain_graph=True)

        self.loss_gen = loss_gan.item()
        self.loss_data = loss_data.item()
        self.loss_ntx = loss_ntx.item() #hsl
        self.loss_mmd = loss_mmd.item() #hsl
        self.loss_total = loss_G.item()
        if self.args.use_contrastive_loss:
            self.loss_con = loss_con.item()
        if self.args.perceptual_loss:
            self.loss_lpips = loss_lpips.item()#loss_lpips.item() # hsl edit
        self.gen_opt.step()

        if self.args.use_contrastive_loss:
            self.gen._update_target_network_parameters()  # update the key encoder

    ## loss function for discriminator D
    ## real to ones, and fake to zeros
    def backward_D_gan(self, netD, real, fake):
        pred_fake = netD.forward(fake.detach())
        pred_real = netD.forward(real)
        loss_D = 0
        fake_score = 0
        real_score = 0
        cnt = 0
        for it, (out_a, out_b) in enumerate(zip(pred_fake, pred_real)):
            #hsl edit---------------------------------------------------------------
            out_fake = torch.sigmoid(out_a).clamp(min=0.0, max=1.0)
            out_real = torch.sigmoid(out_b).clamp(min=0.0, max=1.0)
            all0 = torch.zeros_like(out_fake).cuda(self.gpu).clamp(min=0.0, max=1.0)
            all1 = torch.ones_like(out_real).cuda(self.gpu).clamp(min=0.0, max=1.0)
            ad_fake_loss = nn.functional.binary_cross_entropy(out_fake, all0)
            ad_true_loss = nn.functional.binary_cross_entropy(out_real, all1)
            loss_D += ad_true_loss + ad_fake_loss
            
            #WGAN-GP Loss
            #out_fake = out_a
            #out_real = out_b
            #another_size = out_real.shape[0]
            #epsilon = torch.rand(another_size, 1, 1, 1).cuda()
            #interpolates = (epsilon * real + (1 - epsilon) * fake).requires_grad_(True)
            #critic_interpolates = netD.forward(interpolates)
            
            #gradients = torch.autograd.grad(
            #    outputs=critic_interpolates,
            #    inputs=interpolates,
            #    grad_outputs=torch.ones_like(critic_interpolates),
            #    create_graph=True,
            #    retain_graph=True,
            #)[0]
            
            #gradients = gradients.view(gradients.shape[0], -1)
            #gradient_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean()
            #loss_D += -torch.mean(out_real) + torch.mean(out_fake) + 10 * gradient_penalty

            #hsl edit----------------------------------------------------------------
            fake_score += out_fake#torch.sigmoid(out_fake).clamp(min=0.0, max=1.0) #out_fake hsl edit
            real_score += out_real#torch.sigmoid(out_real).clamp(min=0.0, max=1.0) #out_real hsl edit
            cnt += 1
        loss_D /= cnt
        fake_score /= cnt
        real_score /= cnt
        loss_D.backward() #retain_graph=True
        return loss_D, fake_score, real_score

    def backward_G_gan(self, fake, netD=None):
        outs_fake = netD.forward(fake)
        loss_G = 0
        cnt = 0
        for out_a in outs_fake:
            #hsl edit---------------------------------------------------------------
            outputs_fake = torch.sigmoid(out_a)
            all_ones = torch.ones_like(outputs_fake).cuda(self.gpu)
            loss_G += nn.functional.binary_cross_entropy(outputs_fake, all_ones)
            
            #WGAN-GP
            #outputs_fake = out_a
            #loss_G += -torch.mean(outputs_fake)
            #hsl edit---------------------------------------------------------------
            cnt += 1
        loss_G /= cnt
        return loss_G

    def resume(self, model_dir, train=True):
        checkpoint = torch.load(model_dir, map_location=lambda storage, loc: storage)
        self.gen.load_state_dict(checkpoint['gen'])
        if train:
            self.dis.load_state_dict(checkpoint['dis'])
            self.dis_opt.load_state_dict(checkpoint['dis_opt'])
            self.gen_opt.load_state_dict(checkpoint['gen_opt'])
        return checkpoint['ep'], checkpoint['total_it']

    def state_save(self, filename, ep, total_it):
        state = {'dis': self.dis.state_dict(),
                 'gen': self.gen.state_dict(),
                 'dis_opt': self.dis_opt.state_dict(),
                 'gen_opt': self.gen_opt.state_dict(),
                 'ep': ep,
                 'total_it': total_it
                 }
        time.sleep(5)
        torch.save(state, filename)
        return

    def model_save(self, filename, ep, total_it):
        state = {'dis': self.dis.state_dict(),
                 'gen': self.gen.state_dict(),
                 }
        time.sleep(5)
        torch.save(state, filename)
        return

    def assemble_outputs(self):
        images_source = self.img_s.detach()

        images_target = torch.zeros_like(self.img_s)  # template
        margin = (self.img_s.shape[2] - self.img_t.shape[2]) // 2
        images_target[:, :, margin:-margin, margin:-margin] = self.img_t.detach()

        images_generated = torch.zeros_like(self.img_s)  # template
        margin = (self.img_s.shape[2] - self.img_gen.shape[2]) // 2
        images_generated[:, :, margin:-margin, margin:-margin] = self.img_gen.detach()

        images_blank = torch.zeros_like(self.img_s).detach()  # blank

        row1 = torch.cat((images_source[0:1, ::], images_blank[0:1, ::], images_generated[0:1, ::]), 3)
        row2 = torch.cat((images_target[0:1, ::], images_blank[0:1, ::], images_blank[0:1, ::]), 3)

        return torch.cat((row1, row2), 2)

    def get_outputs(self):
        img_s = self.img_s.detach()
        img_gen = self.img_gen.detach()
        if self.img_var is not None:
            img_var = self.img_var.detach()
        else:
            img_var = None

        if self.per_var is not None:
            per_var = self.per_var.detach()
        else:
            per_var = None

        return [img_s, img_gen, img_var, per_var]


class VGGFeatureExtractor(nn.Module):
    def __init__(self, feature_layer=34, use_bn=False, use_input_norm=True,
                 device=torch.device('cpu')):
        super(VGGFeatureExtractor, self).__init__()
        self.use_input_norm = use_input_norm
        if use_bn:
            model = torchvision.models.vgg19_bn(pretrained=True)
        else:
            model = torchvision.models.vgg19(pretrained=True)
        if self.use_input_norm:
            mean = torch.Tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device)
            # [0.485 - 1, 0.456 - 1, 0.406 - 1] if input in range [-1, 1]
            std = torch.Tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(device)
            # [0.229 * 2, 0.224 * 2, 0.225 * 2] if input in range [-1, 1]
            self.register_buffer('mean', mean)
            self.register_buffer('std', std)
        self.features = nn.Sequential(*list(model.features.children())[:(feature_layer + 1)])
        # No need to BP to variable
        for k, v in self.features.named_parameters():
            v.requires_grad = False

    def forward(self, x):
        # Assume input range is [0, 1]
        if self.use_input_norm:
            x = (x - self.mean) / self.std
        output = self.features(x)
        return (output * 0.5 + 0.5)

# if __name__ == '__main__':
#     input = torch.ones([16,3,64,64])
#     model = VGGFeatureExtractor(feature_layer=34)
#     output = model(input)
#     print(output.size())  # torch.Size([16, 512, 4, 4])

class PerceptualLossVGG19_Per(nn.Module):
    def __init__(self):
        super(PerceptualLossVGG19_Per, self).__init__()
        loss_network = VGGFeatureExtractor(feature_layer=34).eval()
        if torch.cuda.is_available():
            loss_network = loss_network.cuda()
        for param in loss_network.parameters():
            param.requires_grad = False
        self.loss_network = loss_network
        # self.mse_loss = nn.MSELoss()
        self.l1_loss = nn.L1Loss()

    def forward(self, x, y, per_var):
        s = torch.exp(per_var)
        x = self.loss_network(x) * 255
        y = self.loss_network(y) * 255
        return (self.l1_loss(x, y) + torch.mean(torch.mul(s, torch.exp(-torch.div(abs(x - y), s))) - per_var - 1)) / 255

class PerceptualLossVGG19(nn.Module):
    def __init__(self):
        super(PerceptualLossVGG19, self).__init__()
        loss_network = VGGFeatureExtractor(feature_layer=34).eval()
        if torch.cuda.is_available():
            loss_network = loss_network.cuda()
        for param in loss_network.parameters():
            param.requires_grad = False
        self.loss_network = loss_network
        # self.mse_loss = nn.MSELoss()
        self.l1_loss = nn.L1Loss()

    def forward(self, x, y):
        return self.l1_loss(self.loss_network(x), self.loss_network(y))