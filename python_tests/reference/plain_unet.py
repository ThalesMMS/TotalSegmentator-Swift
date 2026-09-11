"""Independent PyTorch test fixture following DNA v0.4.2 PlainConvUNet.

This is a small, adapted oracle, NOT the installed dynamic-network-architectures
package. Layer names and alias registration follow the inspected upstream sources
listed in docs/SOURCES.md. It is never used for Swift inference.
"""
import torch
from torch import nn

class ConvBlock(nn.Module):
    def __init__(self,ci,co,kernel,stride,kw):
        super().__init__()
        self.conv=nn.Conv3d(ci,co,kernel,stride,padding=[(k-1)//2 for k in kernel],bias=kw['conv_bias'])
        ops=[self.conv]
        if kw.get('dropout_op'):
            self.dropout=nn.Dropout3d(**(kw.get('dropout_op_kwargs') or {}));ops.append(self.dropout)
        norm=kw.get('norm_op')
        if norm:
            cls=nn.InstanceNorm3d if 'Instance' in norm else nn.BatchNorm3d
            self.norm=cls(co,**(kw.get('norm_op_kwargs') or {}));ops.append(self.norm)
        activation=kw.get('nonlin')
        if activation:
            cls=nn.LeakyReLU if 'Leaky' in activation else nn.ReLU
            self.nonlin=cls(**(kw.get('nonlin_kwargs') or {}));ops.append(self.nonlin)
        if kw.get('nonlin_first') and norm and activation:ops[-1],ops[-2]=ops[-2],ops[-1]
        self.all_modules=nn.Sequential(*ops)
    def forward(self,x):return self.all_modules(x)

class Stack(nn.Module):
    def __init__(self,count,ci,co,kernel,stride,kw):
        super().__init__()
        self.convs=nn.Sequential(*[ConvBlock(ci if i==0 else co,co,kernel,stride if i==0 else [1,1,1],kw) for i in range(count)])
    def forward(self,x):return self.convs(x)

class Encoder(nn.Module):
    def __init__(self,ci,kw):
        super().__init__();features=kw['features_per_stage']
        self.stages=nn.Sequential(*[nn.Sequential(Stack(kw['n_conv_per_stage'][i],ci if i==0 else features[i-1],features[i],
            kw['kernel_sizes'][i],kw['strides'][i],kw)) for i in range(kw['n_stages'])])
    def forward(self,x):
        skips=[]
        for stage in self.stages:x=stage(x);skips.append(x)
        return skips

class Decoder(nn.Module):
    def __init__(self,encoder,classes,kw):
        super().__init__();self.encoder=encoder
        features=kw['features_per_stage'];n=kw['n_stages'];up=[];stages=[];heads=[]
        for d in range(n-1):
            e=n-2-d;channels=features[e];stride=kw['strides'][e+1]
            up.append(nn.ConvTranspose3d(features[e+1],channels,stride,stride,bias=kw['conv_bias']))
            stages.append(Stack(kw['n_conv_per_stage_decoder'][d],channels*2,channels,kw['kernel_sizes'][e],[1,1,1],kw))
            heads.append(nn.Conv3d(channels,classes,1,bias=True))
        self.transpconvs=nn.ModuleList(up);self.stages=nn.ModuleList(stages);self.seg_layers=nn.ModuleList(heads)
    def forward(self,skips):
        x=skips[-1]
        for d,stage in enumerate(self.stages):x=stage(torch.cat([self.transpconvs[d](x),skips[-2-d]],1))
        return self.seg_layers[-1](x)

class PlainUNet(nn.Module):
    def __init__(self,channels,classes,kwargs):
        super().__init__();self.encoder=Encoder(channels,kwargs);self.decoder=Decoder(self.encoder,classes,kwargs)
    def forward(self,x):return self.decoder(self.encoder(x))

class ResidualBlock(nn.Module):
    def __init__(self,ci,co,kernel,stride,kw):
        super().__init__()
        self.conv1=ConvBlock(ci,co,kernel,stride,kw)
        plain={**kw,'nonlin':None,'dropout_op':None,'nonlin_first':False}
        self.conv2=ConvBlock(co,co,kernel,[1,1,1],plain)
        self.nonlin2=nn.LeakyReLU(**(kw.get('nonlin_kwargs') or {})) if kw.get('nonlin') else nn.Identity()
        ops=[]
        if stride!=[1,1,1]:ops.append(nn.AvgPool3d(stride,stride))
        if ci!=co:ops.append(ConvBlock(ci,co,[1,1,1],[1,1,1],{**plain,'conv_bias':False}))
        self.skip=nn.Sequential(*ops)
    def forward(self,x):return self.nonlin2(self.conv2(self.conv1(x))+self.skip(x))

class ResidualStage(nn.Module):
    def __init__(self,count,ci,co,kernel,stride,kw):
        super().__init__()
        self.blocks=nn.Sequential(*[ResidualBlock(ci if i==0 else co,co,kernel,stride if i==0 else [1,1,1],kw) for i in range(count)])
    def forward(self,x):return self.blocks(x)

class ResidualEncoder(nn.Module):
    def __init__(self,ci,kw):
        super().__init__();features=kw['features_per_stage'];stem=kw.get('stem_channels') or features[0]
        self.stem=Stack(1,ci,stem,kw['kernel_sizes'][0],[1,1,1],kw)
        self.stages=nn.Sequential(*[ResidualStage(kw['n_blocks_per_stage'][i],stem if i==0 else features[i-1],features[i],
            kw['kernel_sizes'][i],kw['strides'][i],kw) for i in range(kw['n_stages'])])
    def forward(self,x):
        x=self.stem(x);skips=[]
        for stage in self.stages:x=stage(x);skips.append(x)
        return skips

class ResidualUNet(nn.Module):
    def __init__(self,channels,classes,kwargs):
        super().__init__();self.encoder=ResidualEncoder(channels,kwargs);self.decoder=Decoder(self.encoder,classes,kwargs)
    def forward(self,x):return self.decoder(self.encoder(x))
