"""Run the official CT-Mamba on a Mac (Apple GPU "mps" or CPU) without editing third_party/.

Why this is needed: CT-Mamba's Mamba layers call mamba_ssm.selective_scan_fn, a CUDA-only
kernel (third_party/CT-Mamba/mamba.py, forward_corev0), and the official code calls .cuda()
in several places (mamba.py lines 212, 215, 368; NPSloss.py lines 254-261). Neither works on
a Mac. Everything here is a RUNTIME patch for this process only:

  1. selective_scan_ref(): the selective scan in plain PyTorch. It is a line-by-line port of
     mamba_ssm's own reference implementation (mamba_ssm/ops/selective_scan_interface.py,
     selective_scan_ref), with the same arguments (u, delta, A, B, C, D, z, delta_bias,
     delta_softplus, return_last_state) and the same maths: discretise with
     dA = exp(delta * A), dBu = delta * B * u, then the recurrence x_t = dA_t x_{t-1} + dBu_t,
     y_t = C_t . x_t, plus the D skip term and the optional silu(z) gate. mamba_ssm's CUDA
     kernel computes the same thing (it is tested against this reference).
  2. A stand-in `mamba_ssm` package in sys.modules whose selective_scan_fn is that function,
     so `from mamba_ssm.ops.selective_scan_interface import selective_scan_fn` in mamba.py
     picks it up.
  3. torch.Tensor.cuda / nn.Module.cuda redirected to the chosen device (the scan-order
     tables in mamba.py are plain tensor attributes, not buffers, so they must be created
     on the right device: choose the device BEFORE building the model).
  4. a no-op stand-in for IPython.display.clear_output (imported, never called, by subnet.py).
  5. pretend_cuda(): torch.cuda.is_available() returns True only while the repo wrapper
     (ldct/models/ct_mamba.py) builds the model, so its "needs CUDA" guard lets it through.
"""
import sys
import types
from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat

_DEVICE = torch.device("cpu")


def selective_scan_ref(u, delta, A, B, C, D=None, z=None, delta_bias=None, delta_softplus=False,
                       return_last_state=False):
    """u: (b, d, L); delta: (b, d, L); A: (d, n); B, C: (d, n) or (b, n, L) or (b, g, n, L);
    D: (d,); z: (b, d, L); delta_bias: (d,). Returns out (b, d, L) [, last_state (b, d, n)]."""
    dtype_in = u.dtype
    u = u.float()
    delta = delta.float()
    if delta_bias is not None:
        delta = delta + delta_bias[..., None].float()
    if delta_softplus:
        delta = F.softplus(delta)
    batch, dim, dstate = u.shape[0], A.shape[0], A.shape[1]
    is_variable_B = B.dim() >= 3
    is_variable_C = C.dim() >= 3
    if A.is_complex():
        if is_variable_B:
            B = torch.view_as_complex(rearrange(B.float(), "... (L two) -> ... L two", two=2))
        if is_variable_C:
            C = torch.view_as_complex(rearrange(C.float(), "... (L two) -> ... L two", two=2))
    else:
        B = B.float()
        C = C.float()
    x = A.new_zeros((batch, dim, dstate))
    ys = []
    deltaA = torch.exp(torch.einsum("bdl,dn->bdln", delta, A))
    if not is_variable_B:
        deltaB_u = torch.einsum("bdl,dn,bdl->bdln", delta, B, u)
    elif B.dim() == 3:
        deltaB_u = torch.einsum("bdl,bnl,bdl->bdln", delta, B, u)
    else:
        B = repeat(B, "B G N L -> B (G H) N L", H=dim // B.shape[1])
        deltaB_u = torch.einsum("bdl,bdnl,bdl->bdln", delta, B, u)
    if is_variable_C and C.dim() == 4:
        C = repeat(C, "B G N L -> B (G H) N L", H=dim // C.shape[1])
    last_state = None
    for i in range(u.shape[2]):
        x = deltaA[:, :, i] * x + deltaB_u[:, :, i]
        if not is_variable_C:
            y = torch.einsum("bdn,dn->bd", x, C)
        elif C.dim() == 3:
            y = torch.einsum("bdn,bn->bd", x, C[:, :, i])
        else:
            y = torch.einsum("bdn,bdn->bd", x, C[:, :, :, i])
        if i == u.shape[2] - 1:
            last_state = x
        if y.is_complex():
            y = y.real * 2
        ys.append(y)
    y = torch.stack(ys, dim=2)  # (b, d, L)
    out = y if D is None else y + u * rearrange(D, "d -> d 1")
    if z is not None:
        out = out * F.silu(z)
    out = out.to(dtype=dtype_in)
    return out if not return_last_state else (out, last_state)


# the CUDA kernel's public name, same signature
selective_scan_fn = selective_scan_ref


def install(device):
    """Install the patches for this process. Call BEFORE the model is built."""
    global _DEVICE
    _DEVICE = torch.device(device)
    if "mamba_ssm" not in sys.modules or not getattr(sys.modules["mamba_ssm"], "_ldct_cpu_stand_in", False):
        pkg = types.ModuleType("mamba_ssm"); pkg._ldct_cpu_stand_in = True
        ops = types.ModuleType("mamba_ssm.ops")
        ssi = types.ModuleType("mamba_ssm.ops.selective_scan_interface")
        ssi.selective_scan_fn = selective_scan_fn
        ssi.selective_scan_ref = selective_scan_ref
        pkg.ops, ops.selective_scan_interface = ops, ssi
        sys.modules.update({"mamba_ssm": pkg, "mamba_ssm.ops": ops, "mamba_ssm.ops.selective_scan_interface": ssi})
    try:   # third_party/CT-Mamba/subnet.py line 10 imports a notebook helper it never calls
        import IPython.display  # noqa: F401
    except ImportError:
        ip = types.ModuleType("IPython"); disp = types.ModuleType("IPython.display")
        disp.clear_output = lambda *a, **k: None; ip.display = disp
        sys.modules.update({"IPython": ip, "IPython.display": disp})
    torch.Tensor.cuda = lambda self, *a, **k: self.to(_DEVICE)
    nn.Module.cuda = lambda self, *a, **k: self.to(_DEVICE)
    return _DEVICE


@contextmanager
def pretend_cuda():
    """torch.cuda.is_available() -> True, only inside this block."""
    real = torch.cuda.is_available
    torch.cuda.is_available = lambda: True
    try:
        yield
    finally:
        torch.cuda.is_available = real


def load_ct_mamba(weights, device):
    """The repo's own wrapper (ldct.models.build_model('ct_mamba')) with the trained weights,
    on `device`, in eval mode. Returns (wrapper, checkpoint metadata)."""
    install(device)
    from ldct.models import build_model
    with pretend_cuda():
        model = build_model("ct_mamba")
    ck = torch.load(weights, map_location="cpu", weights_only=False)
    state = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    model.load_state_dict(state, strict=True)   # raises if any weight is missing or extra
    model.to(device).eval()
    meta = {k: v for k, v in ck.items() if k != "model" and not isinstance(v, (dict, torch.Tensor))} if isinstance(ck, dict) else {}
    return model, meta
