"""Compile the four three-electrode source encoders into one grouped-convolution graph."""
import torch
from torch import nn
from fast_readout import normalized


def conv(layers,common_input=False):
    first=layers[0];count=len(layers);factor=1 if common_input else count
    module=nn.Conv1d(first.in_channels*factor,first.out_channels*count,first.kernel_size,
                     stride=first.stride,padding=first.padding,dilation=first.dilation,
                     groups=first.groups*factor,bias=first.bias is not None,padding_mode=first.padding_mode)
    with torch.no_grad():
        module.weight.copy_(torch.cat([m.weight for m in layers]))
        if first.bias is not None:module.bias.copy_(torch.cat([m.bias for m in layers]))
    return module


def norm(layers):
    first=layers[0];count=len(layers)
    result=nn.GroupNorm(count*first.num_groups,count*first.num_channels,eps=first.eps)
    with torch.no_grad():
        result.weight.copy_(torch.cat([m.weight for m in layers]));result.bias.copy_(torch.cat([m.bias for m in layers]))
    return result


class Grouped(nn.Module):
    def __init__(self,encoders):
        super().__init__()
        self.count=len(encoders)
        self.proj=conv([m.map for m in encoders],True);self.direct=conv([m.direct for m in encoders],True)
        layers=[]
        for block in zip(*(m.temporal for m in encoders)):
            if isinstance(block[0],nn.Conv1d):layers.append(conv(block))
            elif isinstance(block[0],nn.GroupNorm):layers.append(norm(block))
            elif isinstance(block[0],nn.SiLU):layers.append(nn.SiLU())
            else:raise TypeError(type(block[0]))
        self.temporal=nn.Sequential(*layers)
        self.norm=norm([m.norm for m in encoders])

    def forward(self,raw):
        x=raw.reshape(1,-1,raw.size(-1));projected=self.proj(x)
        encoded=self.norm(self.direct(x)+projected+self.temporal(projected))
        encoded=encoded-encoded.mean(-1,keepdim=True)
        return normalized(encoded.reshape(self.count,-1,x.size(-1)))
