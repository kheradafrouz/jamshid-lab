import sys

sys.path.insert(0, r"E:\Project\Jamshid\laboratory\src")

import torch
import torch.nn.functional as F

from jamshid_lab.modules.deltanet import GatedDeltaNetCore, l2_normalize

torch.manual_seed(4)
core = GatedDeltaNetCore(d_model=16, n_head=2, head_dim=8).eval()
x = torch.randn(1, 3, 16)
B, T, H, hd = 1, 3, 2, 8
with torch.no_grad():
    y_core = core(x)
    q = l2_normalize(core.q_proj(x).view(B, T, H, hd)).transpose(1, 2)
    k = l2_normalize(core.k_proj(x).view(B, T, H, hd)).transpose(1, 2)
    v = core.v_proj(x).view(B, T, H, hd).transpose(1, 2)
    beta = torch.sigmoid(core.beta_proj(x)).unsqueeze(-1).transpose(1, 2)
    alpha = torch.exp(-F.softplus(core.decay_proj(x))).unsqueeze(-1).transpose(1, 2)

# "core-style" loop (exactly as implemented)
state = torch.zeros(B, H, hd, hd)
outs_core = []
for t in range(T):
    kt = k[:, :, t].float()
    vt = v[:, :, t].float()
    qt = q[:, :, t].float()
    bt = beta[:, :, t].float()
    at = alpha[:, :, t].float()
    state = at.unsqueeze(-1) * state
    sk = torch.matmul(state, kt.unsqueeze(-1))
    state = state - bt.unsqueeze(-1) * torch.matmul(sk, kt.unsqueeze(-2))
    state = state + bt.unsqueeze(-1) * torch.matmul(vt.unsqueeze(-1), kt.unsqueeze(-2))
    outs_core.append(torch.matmul(state, qt.unsqueeze(-1)).squeeze(-1))

# "test-style" per (b, h) reference
S = torch.zeros(B, H, hd, hd)
outs_ref = torch.zeros(B, H, T, hd)
for t in range(T):
    for b in range(B):
        for h in range(H):
            kt = k[b, h, t]
            vt = v[b, h, t]
            qt = q[b, h, t]
            S[b, h] = alpha[b, h, t, 0] * S[b, h]
            sk = S[b, h] @ kt
            S[b, h] = S[b, h] - beta[b, h, t, 0] * torch.outer(sk, kt)
            S[b, h] = S[b, h] + beta[b, h, t, 0] * torch.outer(vt, kt)
            outs_ref[b, h, t] = S[b, h] @ qt

oc = torch.stack(outs_core, dim=1)  # [B, T, H, hd]
print("core-loop vs test-style:", (oc.transpose(1, 2) - outs_ref).abs().max().item())
print("core module vs core-loop:", (y_core.view(B, T, H, hd) - oc).abs().max().item())
print("oc[0,0,1,:4]", oc[0, 0, 1, :4].tolist())
print("or[0,0,1,:4]", outs_ref[0, 0, 1, :4].tolist())
