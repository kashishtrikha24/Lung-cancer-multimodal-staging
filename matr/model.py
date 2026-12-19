"""
MATR: modality encoders -> masked gated intermediate fusion -> GRU over visits
with temporal attention -> stage head + progression head (+ auxiliary heads).
Equations follow the slides (Steps 1-3).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

D_MODEL = 128


class Volume3DEncoder(nn.Module):
    """Small 3D CNN trained from scratch (a Med3D/CT-FM backbone could replace it).
    F_k = E_k(X_k);  z_k = W_k GAP(F_k). Larger real volumes get a fourth block."""
    def __init__(self, d=D_MODEL, ch=(8, 16, 32)):
        super().__init__()
        layers, cin = [], 1
        for c in ch:
            layers += [nn.Conv3d(cin, c, 3, padding=1), nn.GroupNorm(4, c), nn.ReLU(), nn.MaxPool3d(2) if c != ch[-1] else nn.Identity()]
            cin = c
        self.features = nn.Sequential(*layers)       # last block -> Grad-CAM target
        self.proj = nn.Sequential(nn.Linear(cin, d), nn.ReLU())
        self.last_maps = None

    def forward(self, x):
        f = self.features(x)
        if f.requires_grad:
            f.retain_grad()
        self.last_maps = f
        return self.proj(f.mean(dim=(2, 3, 4)))      # GAP -> W_k


class SlideEncoder(nn.Module):
    """h_WSI = [mean_s e_s || max_s e_s] over a patient's slides, then -> 128."""
    def __init__(self, d_in=768, d=D_MODEL):
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(2 * d_in), nn.Dropout(0.5), nn.Linear(2 * d_in, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, d), nn.ReLU())

    def forward(self, e, n):
        S = e.shape[1]
        valid = (torch.arange(S, device=e.device)[None] < n[:, None]).float()[..., None]
        mean = (e * valid).sum(1) / valid.sum(1).clamp_min(1)
        mx = (e - 1e4 * (1 - valid)).max(1).values * (n[:, None] > 0)
        return self.proj(torch.cat([mean, mx], -1))


def mlp_encoder(d_in, hidden, d=D_MODEL, p=0.3):
    return nn.Sequential(nn.Dropout(p), nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(p), nn.Linear(hidden, d), nn.ReLU())


class MATR(nn.Module):
    def __init__(self, n_classes=3, n_genes=2000, n_clin=12, d_wsi=768, vol_shape=(16, 24, 24), d=D_MODEL,
                 modalities=(0, 1, 2, 3, 4), fusion="gated", p_drop_modality=0.2):
        super().__init__()
        self.d, self.K, self.fusion = d, 5, fusion
        self.use = torch.zeros(5); self.use[list(modalities)] = 1
        self.p_drop = p_drop_modality
        ch = (8, 16, 32) if min(vol_shape) < 32 else (8, 16, 32, 64)
        self.enc_ct, self.enc_pet = Volume3DEncoder(d, ch), Volume3DEncoder(d, ch)
        self.enc_wsi = SlideEncoder(d_wsi, d)
        self.enc_gen = mlp_encoder(n_genes, 64, d, p=0.5)       # compression layer
        self.enc_cl = mlp_encoder(n_clin, 64, d, p=0.1)          # 12 -> 64 -> 128
        # gated fusion: g = sigma(W_g z_concat + b_g);  z_fused = MLP(g * z_concat)
        dc = self.K * d + self.K
        self.gate = nn.Linear(dc, dc)
        self.fuse = nn.Sequential(nn.Dropout(0.3), nn.Linear(dc, d), nn.ReLU(), nn.Dropout(0.2))
        # GRU over [z_fused || dt] + temporal attention
        self.gru = nn.GRU(d + 1, d, batch_first=True)
        self.att = nn.Linear(d, 1, bias=False)
        self.head_stage = nn.Linear(d, n_classes)
        self.head_prog = nn.Linear(d, 1)
        self.aux = nn.ModuleList([nn.Linear(d, n_classes) for _ in range(self.K)])   # A_k
        self.late_heads = nn.ModuleList([nn.Linear(d, n_classes) for _ in range(self.K)])

    def _vol(self, enc, x, present):
        """Run the 3D CNN only on visits where the scan exists (missing scans give zeros)."""
        out = x.new_zeros(x.shape[0], self.d)
        idx = present.nonzero().squeeze(1)
        if len(idx):
            out[idx] = enc(x[idx])
        return out

    def encode(self, b, m=None):
        m = b["masks"] if m is None else m
        B, T = b["visit_mask"].shape
        flat = lambda x: x.reshape(B * T, *x.shape[2:])
        z_ct = self._vol(self.enc_ct, flat(b["ct"]), m[..., 0].reshape(-1)).view(B, T, -1)
        z_pet = self._vol(self.enc_pet, flat(b["pet"]), m[..., 1].reshape(-1)).view(B, T, -1)
        z_wsi = self.enc_wsi(b["wsi"], b["wsi_n"])[:, None].expand(B, T, -1)
        z_gen = self.enc_gen(b["gen"])[:, None].expand(B, T, -1)
        z_cl = self.enc_cl(flat(b["clin"])).view(B, T, -1)
        return torch.stack([z_ct, z_pet, z_wsi, z_gen, z_cl], 2)    # B,T,5,d

    def forward(self, b, train_dropout=False, force_mask=None):
        vm = b["visit_mask"]
        B, T = vm.shape
        m = b["masks"] * self.use.to(vm.device)                    # B,T,5
        if force_mask is not None:
            m = m * force_mask.to(m.device)
        if train_dropout and self.p_drop > 0:                      # modality dropout, keep >= 1 input
            keep = (torch.rand_like(m) > self.p_drop).float()
            dropped = m * keep
            none_left = (dropped.sum(-1, keepdim=True) == 0) & (m.sum(-1, keepdim=True) > 0)
            m = torch.where(none_left, m, dropped)
        z = self.encode(b, m)                                       # B,T,5,d
        zm = z * m[..., None]
        z_concat = torch.cat([zm.flatten(2), m], -1)                # B,T,5d+5
        if self.fusion == "gated":
            g = torch.sigmoid(self.gate(z_concat))
            z_fused = self.fuse(g * z_concat)
        elif self.fusion == "early":                               # fixed rule: average of present inputs
            g = None
            z_fused = zm.sum(2) / m.sum(-1, keepdim=True).clamp_min(1)
        else:                                                      # late: average per-modality predictions
            g = None
            z_fused = zm.sum(2) / m.sum(-1, keepdim=True).clamp_min(1)
        x = torch.cat([z_fused, b["dt"][..., None]], -1)
        lengths = vm.sum(1).clamp_min(1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        h, _ = self.gru(packed)
        h, _ = nn.utils.rnn.pad_packed_sequence(h, batch_first=True, total_length=T)
        s = self.att(h).squeeze(-1).masked_fill(~vm, -1e9)
        alpha = torch.softmax(s, 1)                                 # temporal attention
        c = (alpha[..., None] * h).sum(1)
        logits = self.head_stage(c)
        if self.fusion == "late":                                  # average of per-modality stage probabilities
            per = torch.stack([self.late_heads[k](zm[:, :, k]) for k in range(self.K)], 2)  # B,T,5,C
            w = (m * vm[..., None]).unsqueeze(-1)
            probs = (per.softmax(-1) * w).sum((1, 2)) / w.sum((1, 2)).clamp_min(1)
            logits = probs.clamp_min(1e-6).log()
        aux_logits = torch.stack([self.aux[k](z[:, :, k]) for k in range(self.K)], 2)       # B,T,5,C
        return {"logits": logits, "prog_logit": self.head_prog(c).squeeze(-1), "aux": aux_logits,
                "mask": m, "alpha": alpha, "gate": g}


def matr_loss(out, b, lam_p=0.5, lam_a=0.3, class_weight=None):
    """L = CE(stage) + lam_p * v_i * BCE(progression) + lam_a * sum_k m_k CE(A_k z_k).
    class_weight (optional) re-weights the stage classes, for the unbalanced real cohorts."""
    ce = F.cross_entropy(out["logits"], b["y"], weight=class_weight)
    v = b["prog_valid"]
    bce = (F.binary_cross_entropy_with_logits(out["prog_logit"], b["prog"], reduction="none") * v).sum() / v.sum().clamp_min(1)
    m = out["mask"]                                                 # B,T,5
    B, T, K, C = out["aux"].shape
    y = b["y"][:, None, None].expand(B, T, K)
    aux = F.cross_entropy(out["aux"].reshape(-1, C), y.reshape(-1), weight=class_weight, reduction="none").view(B, T, K)
    aux = (aux * m).sum() / m.sum().clamp_min(1)
    return ce + lam_p * bce + lam_a * aux, {"ce": ce.item(), "bce": bce.item(), "aux": aux.item()}
