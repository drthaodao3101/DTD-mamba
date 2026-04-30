import torch
import torch.nn as nn
from models.student.student_vmamba import VSSLayer
from models.student.student_vmamba import VSSM
from fvcore.nn import FlopCountAnalysis, parameter_count_table

class FeatureAdaptor(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.project = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.project(x)


class VMUNet_Stduent(nn.Module):
    def __init__(self, 
                 input_channels=3, 
                 num_classes=1,
                 depths=[1, 1, 1, 2, 1], 
                 depths_decoder=[1, 2, 1, 1, 1],
                 dims=[24, 48, 96, 192,384],
                 dims_decoder=[384, 192,96, 48, 24],
                 drop_path_rate=0.2,
                ):
        super().__init__()

        self.num_classes = num_classes 
        self.feature_adaptors = nn.ModuleDict({
            'E1': FeatureAdaptor(48, 96),
            'E2': FeatureAdaptor(96, 192),
            'E3': FeatureAdaptor(192, 384),
            'E4': FeatureAdaptor(384, 768),
            'B': FeatureAdaptor(384, 768),
            'D4': FeatureAdaptor(384, 768),
            'D3': FeatureAdaptor(192, 384),
            'D2': FeatureAdaptor(96, 192),
            'D1': FeatureAdaptor(48, 96),
        })

        self.feature_adaptors_unet = nn.ModuleDict({
            'E0': FeatureAdaptor(24, 128),
            'E1': FeatureAdaptor(48, 256),
            'E2': FeatureAdaptor(96, 512),
            'E3': FeatureAdaptor(192, 1024),
            'D2': FeatureAdaptor(96, 512),
            'D1': FeatureAdaptor(48, 256),
            'D0': FeatureAdaptor(24, 128),
        })

        self.vmunet = VSSM(in_chans=input_channels,
                           num_classes=num_classes,
                           depths=depths,
                           dims=dims,
                           depths_decoder=depths_decoder,
                           dims_decoder=dims_decoder,
                           drop_path_rate=drop_path_rate,
                           patch_size=2
                        )
    
    def forward(self, x):
        if x.size()[1] == 1:
            x = x.repeat(1,3,1,1)
        logits = self.vmunet(x)
        if self.num_classes == 1: return torch.sigmoid(logits)
        else: return logits
    
    def forward_student(self, x):
        if x.size()[1] == 1:
            x = x.repeat(1,3,1,1)
        logits, student_features = self.vmunet.forward_student(x)
        if self.num_classes == 1: return logits,torch.sigmoid(logits), student_features
        else: return logits, student_features

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    #model = StudentSegmentationNet().to(device)
    model = VMUNet_Stduent(
            num_classes=1,
            input_channels=3
        ).to(device)
    
    dummy_input = torch.randn(1, 3, 256, 256).to(device)

    #total_params = sum(p.numel() for p in model.parameters())
    #trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    #print(f"Total parameters: {total_params:,}")
    #print(f"Trainable parameters: {trainable_params:,}")
    model.eval()
    flops = FlopCountAnalysis(model, dummy_input)
    print(f"FLOPs: {flops.total()/1e9:.2f} GFLOPs")
    print(parameter_count_table(model))


    out = model(dummy_input)
    print(out.shape)  # Expect: [2, 1, 256, 256]