import torch
import torch.nn.functional as F

def spe_conv1d(input, weight):
    _,_,Sw = weight.shape
    input_fre = torch.fft.rfft(input)
    _,_,S = input_fre.shape
    weight = F.pad(weight,(0,S-Sw), value=0)
    output_fre = torch.einsum(
        'B n d, m n d -> B m d',
        input_fre,
        weight
    )
    return torch.fft.irfft(output_fre)


def spe_conv2d(input, weight):
    _,_,Sw1,Sw2 = weight.shape
    input_fre = torch.fft.rfft2(input)
    _,_,S1,S2 = input_fre.shape
    weight = torch.fft.ifftshift(F.pad(torch.fft.fftshift(weight,dim=-2),(0,S2-Sw2,(S1-Sw1-1)//2+1,S1-Sw1-((S1-Sw1-1)//2+1)),value=0),dim=-2)
    output_fre = torch.einsum(
        'B n W H, m n W H -> B m W H',
        input_fre,
        weight
    )
    return torch.fft.irfft2(output_fre)


def spe_conv3d(input, weight):
    _,_,Sw1,Sw2,Sw3 = weight.shape
    input_fre = torch.fft.rfftn(input, dim=(-3,-2,-1))
    _,_,S1,S2,S3 = input_fre.shape
    weight = torch.fft.ifftshift(F.pad(torch.fft.fftshift(weight,dim=[-2,-3]),(0,S3-Sw3,(S2-Sw2-1)//2+1,S2-Sw2-((S2-Sw2-1)//2+1),(S1-Sw1-1)//2+1,S1-Sw1-((S1-Sw1-1)//2+1)),value=0),dim=[-2,-3])
    output_fre = torch.einsum(
        'B n W H D, m n W H D -> B m W H D',
        input_fre,
        weight
    )
    return torch.fft.irfftn(output_fre, dim=(-3,-2,-1))