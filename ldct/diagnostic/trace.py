"""Instrumented CT-Mamba forward pass: the SAME computation as CT_Mamba.forward
(third_party/CT-Mamba/model.py lines 281-309), calling the model's own submodules in the
same order, but returning every intermediate result.

Stages (x = input in [0, 1], shape (B, 1, 64, 64)):
  0 input                     (B, 1, 64, 64)
  1 PFEN output               (B, 32, 64, 64)  "residual1"
  2 cA, cH, cV, cD            (B, 32, 32, 32)  one-level Haar DWT of the PFEN output
  3 cA_output                 (B, 32, 32, 32)  Net_low(cA)
  4 H_fusion, V_fusion, D_fusion (B, 32, 32, 32)  HFEN U-Nets (note: H_fusion is computed from cA, as in model.py line 289)
  5 H_output, V_output, D_output (B, 32, 32, 32)  MSC_Mamba branches
  6 reconstructed_image       (B, 32, 64, 64)  inverse DWT of the cleaned bands
  7 residual_sum              (B, 32, 64, 64)  PFEN output + reconstructed image, before PFFN
  8 PFFN output               (B, 1, 64, 64)   the correction added to the input
  9 output                    (B, 1, 64, 64)   input + correction

Inside Net_H (MSC_Mamba, model.py lines 91-127), with H_input = cat[cH, D_fusion] (64 ch):
  h_resblock (after ResBlock), h_czss1 (after the first CZSS), h_scale1/2/3 (the three
  scales after their 3x3 projections linear1/2/3, all 32x32), h_concat (after concatenation),
  h_mambaout (after the conv block), h_final (after the final CZSS) == H_output.
"""
import ptwt
import torch


def msc_mamba_trace(net, x):
    """MSC_Mamba.forward (model.py lines 91-127), recording the internal steps."""
    rec = {}
    x = net.resblock(x); rec["h_resblock"] = x
    x = x.permute(0, 2, 3, 1).contiguous()
    x1 = net.vssblock1(x).permute(0, 3, 1, 2).contiguous(); rec["h_czss1"] = x1
    x2 = net.resblock(x1)
    x2 = net.patch_embed2(x2); x2 = net.pos_drop(x2)
    x2 = net.vssblock2(x2); x2 = net.vssblock2(x2)
    x2 = net.Final_PatchExpand2D2(x2).permute(0, 3, 1, 2).contiguous()
    x3 = net.resblock(x1)
    x3 = net.patch_embed3(x3); x3 = net.pos_drop(x3)
    x3 = net.vssblock3(x3); x3 = net.vssblock3(x3); x3 = net.vssblock3(x3); x3 = net.vssblock3(x3)
    x3 = net.Final_PatchExpand2D3(x3).permute(0, 3, 1, 2).contiguous()
    x1 = net.linear1(x1); x2 = net.linear2(x2); x3 = net.linear3(x3)
    rec["h_scale1"], rec["h_scale2"], rec["h_scale3"] = x1, x2, x3
    x123 = torch.cat((x1, x2, x3), dim=1); rec["h_concat"] = x123
    x123 = net.mambaout(x123); rec["h_mambaout"] = x123
    x123 = net.vssblock(x123.permute(0, 2, 3, 1).contiguous()).permute(0, 3, 1, 2).contiguous()
    rec["h_final"] = x123
    return x123, rec


@torch.no_grad()
def trace(model, x, inner=True):
    """model: the repo wrapper (ldct.models.ct_mamba.CTMamba) or the bare CT_Mamba net.
    Returns an ordered dict of every stage (see module docstring)."""
    net = getattr(model, "net", model)
    s = {"input": x}
    residual = x
    x = net.PFEN(x); s["pfen"] = x
    residual1 = x
    cA, (cH, cV, cD) = ptwt.wavedec2(x, net.wavelet, level=1)
    s.update(cA=cA, cH=cH, cV=cV, cD=cD)
    cA_output = net.Net_low(cA); s["cA_output"] = cA_output
    H_fusion = net.UNet_H(cA)          # model.py line 289: computed from cA (sic), kept as is
    V_fusion = net.UNet_V(cV)
    D_fusion = net.UNet_D(cD)
    s.update(H_fusion=H_fusion, V_fusion=V_fusion, D_fusion=D_fusion)
    H_input = torch.cat([cH, D_fusion], dim=1)
    V_input = torch.cat([cV, D_fusion], dim=1)
    D_input = torch.cat([cD, V_fusion, H_fusion], dim=1)
    if inner:
        H_output, rec = msc_mamba_trace(net.Net_H, H_input)
        s.update(rec)
    else:
        H_output = net.Net_H(H_input)
    D_output = net.Net_D(D_input)
    V_output = net.Net_V(V_input)
    s.update(H_output=H_output, V_output=V_output, D_output=D_output)
    recon = ptwt.waverec2((cA_output, (H_output, V_output, D_output)), net.wavelet); s["recon"] = recon
    residual_sum = residual1 + recon; s["residual_sum"] = residual_sum
    corr = net.PFFN(residual_sum); s["pffn"] = corr
    s["output"] = corr + residual
    return s


# stage order and labels used in tables and plots (the numbers follow the task description)
STAGES = [("input", "0 input"), ("pfen", "1 PFEN"), ("cA", "2 cA"), ("cH", "2 cH"), ("cV", "2 cV"), ("cD", "2 cD"),
          ("cA_output", "3 cA_output"), ("H_fusion", "4 H_fusion"), ("V_fusion", "4 V_fusion"), ("D_fusion", "4 D_fusion"),
          ("H_output", "5 H_output"), ("V_output", "5 V_output"), ("D_output", "5 D_output"),
          ("recon", "6 reconstructed"), ("residual_sum", "7 residual_sum"), ("pffn", "8 PFFN (correction)"), ("output", "9 output")]
INNER = [("h_resblock", "H: ResBlock"), ("h_czss1", "H: CZSS 1"), ("h_scale1", "H: scale 1 (32x32)"),
         ("h_scale2", "H: scale 2 (16x16)"), ("h_scale3", "H: scale 3 (8x8)"), ("h_concat", "H: concat"),
         ("h_mambaout", "H: conv block"), ("h_final", "H: final CZSS")]
