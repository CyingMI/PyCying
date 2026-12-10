import torch.nn.functional as F

def spa_conv1d(input, weight, padding_mode='circular'):
    C,_,S = weight.shape
    padding = ((S-1)//2, S-1-(S-1)//2)
    input = F.pad(input, padding, padding_mode)
    return F.conv1d(input, weight, groups=C)

def spa_conv2d(input, weight, padding_mode='circular'):
    C,_,S1,S2 = weight.shape
    padding = ((S2-1)//2, S2-1-(S2-1)//2, (S1-1)//2, S1-1-(S1-1)//2)
    input = F.pad(input, padding, padding_mode)
    return F.conv2d(input, weight, groups=C)

def spa_conv3d(input, weight, padding_mode='circular'):
    C,_,S1,S2,S3 = weight.shape
    padding = ((S3-1)//2, S3-1-(S3-1)//2, (S2-1)//2, S2-1-(S2-1)//2, (S1-1)//2, S1-1-(S1-1)//2)
    input = F.pad(input, padding, padding_mode)
    return F.conv3d(input, weight, groups=C)