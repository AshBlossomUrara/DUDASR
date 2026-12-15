import torch
import torch.nn as nn
from SimCLR.resblock_simclr import Resb_SimCLR #hsl add
#from utils import util #hsl
import random #hsl

def make_model(args, parent=False):
    return De_resnet_uncertainty(args)

#hsl-------------------------------------------------------------------------------
class Encoder(nn.Module):
    def __init__(self):
        super(Encoder, self).__init__()

        self.E = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.1, True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.1, True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.1, True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.1, True),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.1, True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.1, True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.mlp = nn.Sequential(
            nn.Linear(256, 256),
            nn.LeakyReLU(0.1, True),
            nn.Linear(256, 256),
        )

    def forward(self, x):
        fea = self.E(x).squeeze(-1).squeeze(-1)
        out = self.mlp(fea)

        return fea, out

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

#hsl-------------------------------------------------------------------------------

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.prelu = nn.PReLU()
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x):
        residual = self.conv1(x)
        residual = self.prelu(residual)
        residual = self.conv2(residual)
        return x + residual

class De_resnet_uncertainty(nn.Module):
    def __init__(self, args):
        super(De_resnet_uncertainty, self).__init__()
        n_res_blocks = args.n_res_blocks
        scale = int(args.scale)
        
        self.hsl_encoder = Resb_SimCLR(encoder=Encoder()) #hsl
        self.block_input = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.PReLU()
        )
        self.res_blocks = nn.ModuleList([ResidualBlock(64) for _ in range(n_res_blocks)])
        self.scale = scale
        if self.scale == 4:
            self.down_sample = nn.Sequential(
                nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
                nn.PReLU(),
                nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
                nn.PReLU()
            )
        elif self.scale == 2:
            self.down_sample = nn.Sequential(
                nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
                nn.PReLU(),
            )
        self.block_output = nn.Conv2d(64, 3, kernel_size=3, padding=1)
        # self.b = nn.Parameter(torch.tensor(1.0))
        self.var = nn.Sequential(*[nn.Conv2d(64, 64, kernel_size=3, padding=1),nn.ELU(),nn.Conv2d(64, 64, kernel_size=3, padding=1),nn.ELU(),nn.Conv2d(64, 3, kernel_size=3, padding=1),nn.ELU()])

        self.per_var = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ELU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ELU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ELU(inplace=True)
        )

    def forward(self, x):
        #hsl-----------------------------------------------------------------------------
        #print("img_s:",self.img_s.size())
        patch_dataset = DatasetFromFolder_hsl()
        img_s_hsl = x #Tensor
        #print("x.size():",x.size()) ##torch.Size([16, 3, 256, 256])
        img_s_hsl = img_s_hsl.detach().cpu().numpy().transpose(0, 2, 3, 1) #Numpy
        
        img_patch_i, img_patch_j = patch_dataset.get_aug_patch(img_s_hsl)
        #print("\n")
        #print("img_patch_i:",img_patch_i.size()) ##torch.Size([16, 3, 200, 200])
        #print("img_patch_j:",img_patch_j.size()) ##torch.Size([16, 3, 200, 200])
        #print("\n")
        # degradation-aware represenetion learning
        h_i, h_j, mlp_i, mlp_j = self.hsl_encoder(img_patch_i, img_patch_j)
        #print("\n")
        #print("mlp_i:",mlp_i.size()) ##torch.Size([16, 3, 200, 200])
        #print("mlp_i:",mlp_i.size()) ##torch.Size([16, 3, 200, 200])
        #print("\n")
        #hsl-----------------------------------------------------------------------------
        
        img_patch_i = self.block_input(img_patch_i) #hsl
        img_patch_j = self.block_input(img_patch_j) #hsl
        block = self.block_input(x)
        for res_block in self.res_blocks:
            block = res_block(block)
            img_patch_i = res_block(img_patch_i)#hsl
            img_patch_j = res_block(img_patch_j)#hsl
        if self.down_sample:
            block = self.down_sample(block)
            img_patch_i = self.down_sample(img_patch_i)#hsl
            img_patch_j = self.down_sample(img_patch_j)#hsl
        var = self.var(block)
        var_i = self.var(img_patch_i) #hsl
        var_j = self.var(img_patch_j) #hsl
        per_var = self.per_var(block)
        per_var_i = self.per_var(img_patch_i) #hsl
        per_var_j = self.per_var(img_patch_j) #hsl
        block = self.block_output(block)
        
        #return [block, var, per_var]
        return [block, var, per_var, mlp_i, mlp_j, var_i, var_j, per_var_i, per_var_j]#hsl edit and add.
        #return [block, var, per_var, mlp_i, mlp_j, img_patch_i, img_patch_j]#hsl edit and add.
