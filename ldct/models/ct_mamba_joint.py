"""CT-Mamba + 2.5D refiner trained TOGETHER (added 15 Dec; docs/success_criteria_joint.md).

The refiners of final-week step 3 sat on a FROZEN CT-Mamba; this model trains both parts end to
end, so CT-Mamba can learn to keep tumours (as in the control) while the refiner adds the
neighbouring-slice information that gave the 2.5D refiner the best PSNR.

    input  (B, 3, 64, 64) in [0, 1]: noisy slices [z-1, z, z+1]
    stage A  a = CT-Mamba(noisy z)                          (official network, 50.8 M parameters)
    stage B  out = a + U-Net([z-1, z, z+1, a])              (ct_mamba_refiner, in_channels 4, 2.1 M)
    output (B, 1, 64, 64)

The refiner's last layer is zero-initialised, so the untrained joint model returns CT-Mamba's
output exactly. CT-Mamba only accepts 64x64 inputs, so the whole joint model is trained on 64x64
patches and run in overlapping 64x64 tiles (configs/models/ct_mamba_joint.yaml), exactly like
the control. CT-Mamba's loss-side modules (`nps`, incl. the frozen ResNet-50) are carried along
for checkpoint compatibility and are not trained (loss_modules).
"""
import torch
import torch.nn as nn

from ldct.models.ct_mamba import CTMamba
from ldct.models.ct_mamba_refiner import Refiner


class CTMambaJoint(nn.Module):
    loss_modules = ("nps",)

    def __init__(self, channels=(32, 64, 128, 256)):
        super().__init__()
        self.mamba = CTMamba()
        self.refiner = Refiner(tuple(channels), in_channels=4)

    @property
    def nps(self):
        return self.mamba.nps

    def forward(self, x):
        if x.shape[1] != 3:
            raise ValueError(f"the joint model takes 3 channels [noisy z-1, z, z+1], got {x.shape[1]}")
        a = self.mamba(x[:, 1:2])
        return self.refiner(torch.cat([x, a], 1))


def build(channels=(32, 64, 128, 256)):
    return CTMambaJoint(channels)
