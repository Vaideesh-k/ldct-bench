"""Knock-out forward pass for CT-Mamba (diagnostic part 2).

The SAME computation as CT_Mamba.forward (third_party/CT-Mamba/model.py lines 281-309) and as
ldct/diagnostic/trace.py, calling the model's own trained submodules, but with optional
knock-outs applied on the fly. Nothing in third_party/ is edited; no weights are changed.

Knock-outs inside an MSC_Mamba block (Net_H, Net_V, Net_D and Net_low's multi-scale block).
The block computes three scales from the same features and merges them:
    x1 = linear1(full-size 32x32 path)        "scale 1"
    x2 = linear2(16x16 path, expanded back)   "scale 2"
    x3 = linear3(8x8 path, expanded back)     "scale 3"
    merged = mambaout(cat[x1, x2, x3]) -> final CZSS
Knock-outs act on x1/x2/x3 exactly where they enter the concatenation (after their 3x3
projections, which is the last moment they are separate):
    K1  x3 := 0                (no 8x8 scale)
    K2  x2 := 0                (no 16x16 scale)
    K3  x2 := 0, x3 := 0       (no coarse scales)
    K4  x2 := x1, x3 := x1     ("no vote": the merge block sees only the fine scale, three times)

Knock-outs inside Net_low (MambaLowLayer, model.py lines 160-187). Net_low splits its 32 input
channels in two halves: channels 0-15 go through FFTNet, channels 16-31 through ResNet10; the
two outputs are concatenated and fed to Net_low's MSC_Mamba block.
    K5_fft     FFTNet output := 0
    K5_resnet  ResNet10 output := 0
Note: ResNet10.forward (third_party/CT-Mamba/resnet.py lines 68-73) recomputes `out` from the
input on its last line, so its two residual layers are computed and thrown away: the "ResNet
path" is in effect one 3x3 conv + BatchNorm + PReLU. We reproduce that as is.

Branch swap (necessity tests N1-N4): `swap` replaces a branch output (cA_output, H_output,
V_output or D_output) with a given tensor before the inverse wavelet transform.
"""
import ptwt
import torch


KOS = ("K1", "K2", "K3", "K4")
PLACEMENTS = {"HV": ("H", "V"), "HVD": ("H", "V", "D"), "low": ("low",), "all": ("H", "V", "D", "low")}


def msc_forward(net, x, ko=None, rec=None, pre="h_"):
    """MSC_Mamba.forward with an optional knock-out (see module docstring). Records the same
    internal steps as trace.msc_mamba_trace when rec is a dict (keys prefixed with pre)."""
    def put(k, v):
        if rec is not None:
            rec[pre + k] = v
    x = net.resblock(x); put("resblock", x)
    x = x.permute(0, 2, 3, 1).contiguous()
    x1 = net.vssblock1(x).permute(0, 3, 1, 2).contiguous(); put("czss1", x1)
    need2 = ko not in ("K2", "K3", "K4")       # skipped paths are replaced anyway: same result, less work
    need3 = ko not in ("K1", "K3", "K4")
    if need2:
        x2 = net.resblock(x1)
        x2 = net.patch_embed2(x2); x2 = net.pos_drop(x2)
        x2 = net.vssblock2(x2); x2 = net.vssblock2(x2)
        x2 = net.Final_PatchExpand2D2(x2).permute(0, 3, 1, 2).contiguous()
    if need3:
        x3 = net.resblock(x1)
        x3 = net.patch_embed3(x3); x3 = net.pos_drop(x3)
        x3 = net.vssblock3(x3); x3 = net.vssblock3(x3); x3 = net.vssblock3(x3); x3 = net.vssblock3(x3)
        x3 = net.Final_PatchExpand2D3(x3).permute(0, 3, 1, 2).contiguous()
    x1 = net.linear1(x1)
    x2 = net.linear2(x2) if need2 else (x1.clone() if ko == "K4" else torch.zeros_like(x1))
    x3 = net.linear3(x3) if need3 else (x1.clone() if ko == "K4" else torch.zeros_like(x1))
    put("scale1", x1); put("scale2", x2); put("scale3", x3)
    x123 = torch.cat((x1, x2, x3), dim=1); put("concat", x123)
    x123 = net.mambaout(x123); put("mambaout", x123)
    x123 = net.vssblock(x123.permute(0, 2, 3, 1).contiguous()).permute(0, 3, 1, 2).contiguous()
    put("final", x123)
    return x123


def low_forward(nl, x, ko=None, k5=None, rec=None):
    """MambaLowLayer.forward with optional knock-outs. Records l_fft_in, l_fft, l_res_in, l_res,
    l_cat and Net_low's MSC_Mamba steps (l_resblock ... l_final)."""
    C = x.shape[1]
    a_in, b_in = torch.split(x, C // 2, dim=1)
    a = nl.fftnet(a_in)
    b = nl.resnet10(b_in)
    if k5 == "fft":
        a = torch.zeros_like(a)
    elif k5 == "resnet":
        b = torch.zeros_like(b)
    out = torch.cat((a, b), dim=1)
    if rec is not None:
        rec.update(l_fft_in=a_in, l_fft=a, l_res_in=b_in, l_res=b, l_cat=out)
    return msc_forward(nl.mambalayer, out, ko, rec, "l_")


@torch.no_grad()
def forward(model, x, ko=None, where=(), k5=None, rec=None, inner_H=False):
    """Full CT-Mamba forward. ko in KOS applied to the branches in `where` (subset of
    H, V, D, low); k5 in (None, 'fft', 'resnet'). Returns (output, parts) where parts holds what
    `compose` needs to rebuild the output with a swapped branch."""
    net = getattr(model, "net", model)
    s = rec if rec is not None else {}
    s["input"] = x
    p = net.PFEN(x); s["pfen"] = p
    cA, (cH, cV, cD) = ptwt.wavedec2(p, net.wavelet, level=1)
    s.update(cA=cA, cH=cH, cV=cV, cD=cD)
    cA_out = low_forward(net.Net_low, cA, ko if "low" in where else None, k5, rec)
    H_f = net.UNet_H(cA)          # model.py line 289: computed from cA (sic), kept as is
    V_f = net.UNet_V(cV)
    D_f = net.UNet_D(cD)
    s.update(H_fusion=H_f, V_fusion=V_f, D_fusion=D_f)
    H_out = msc_forward(net.Net_H, torch.cat([cH, D_f], 1), ko if "H" in where else None, rec if inner_H else None, "h_")
    D_out = msc_forward(net.Net_D, torch.cat([cD, V_f, H_f], 1), ko if "D" in where else None)
    V_out = msc_forward(net.Net_V, torch.cat([cV, D_f], 1), ko if "V" in where else None)
    s.update(cA_output=cA_out, H_output=H_out, V_output=V_out, D_output=D_out)
    out = compose(net, x, p, cA_out, H_out, V_out, D_out, s)
    return out, dict(input=x, pfen=p, cA_output=cA_out, H_output=H_out, V_output=V_out, D_output=D_out)


@torch.no_grad()
def compose(net, x, pfen, cA_out, H_out, V_out, D_out, rec=None):
    """Last part of CT_Mamba.forward: inverse DWT of the cleaned bands, add PFEN, PFFN, add input."""
    recon = ptwt.waverec2((cA_out, (H_out, V_out, D_out)), net.wavelet)
    rs = pfen + recon
    corr = net.PFFN(rs)
    out = corr + x
    if rec is not None:
        rec.update(recon=recon, residual_sum=rs, pffn=corr, output=out)
    return out


@torch.no_grad()
def swap_output(model, parts, branch, replacement):
    """Output with ONE branch output replaced (N1-N4). parts from forward(); branch in
    cA_output, H_output, V_output, D_output; replacement broadcastable to the branch's shape."""
    net = getattr(model, "net", model)
    b = dict(parts)
    b[branch] = replacement.expand_as(parts[branch])
    return compose(net, b["input"], b["pfen"], b["cA_output"], b["H_output"], b["V_output"], b["D_output"])


LOW_STAGES = [("cA", "cA (Net_low input)"), ("l_fft_in", "FFT path in (ch 0-15)"), ("l_fft", "FFT path out"),
              ("l_res_in", "ResNet path in (ch 16-31)"), ("l_res", "ResNet path out"), ("l_cat", "concat (FFT|ResNet)"),
              ("l_resblock", "low: ResBlock"), ("l_czss1", "low: CZSS 1"), ("l_scale1", "low: scale 1 (32x32)"),
              ("l_scale2", "low: scale 2 (16x16)"), ("l_scale3", "low: scale 3 (8x8)"), ("l_concat", "low: concat"),
              ("l_mambaout", "low: conv block"), ("l_final", "low: final CZSS = cA_output")]
