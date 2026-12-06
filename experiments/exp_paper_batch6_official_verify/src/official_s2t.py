# -*- coding: utf-8 -*-
"""Part A · 官方 S²Transformer（hongyichenhitsz/S2Transformer @ 2f028c22）忠实适配。

严格保留官方模型结构与超参（in_channels=1, dims=960, 2×WindowAttBlock, hidden=960,
heads=8, mlp_ratio=1, horizon=24），仅做下列最小工程兼容（全部在 REPORT.md 逐行披露）：
  C1  节点数/球谐位置编码参数化：node_num=100，lonlat_emb 由 l=0..3 共 16 阶实球谐基计算；
  C2  设备放置与就地修改修复：.type(LongTensor/FloatTensor) → .long()/.float()；register_buffer；
      Attention bias 先 clone 再 masked_fill_；softmax 强制 FP32；eval 时 dropout 正确关闭
      （官方源码 torch.dropout(..., train=True) 在推理期仍随机丢弃，破坏确定性与 T3/T8）；
  C3  timm 缺失时使用参数名逐位一致（fc1/act/drop1/fc2/drop2）的本地 Mlp；
  C4  metis 缺失时回退到基于同一高斯核邻接矩阵归一化拉普拉斯特征向量的确定性等规模谱划分
      （P=10，每组 10 站，0 填充位，seed=2025）。

零参数冻结可靠度折扣（Official S²T Frozen +Rel）：
  与 Original 载入同一 .pt（strict=True），eval()，0 新增参数、0 微调；
  在 sattn 列偏置、节点→子图加权池化、nattn 列偏置三处同步注入 log(r+eps) / (r+eps) 权重。
  当 rel ≡ 1.0 时逐比特退化为官方等权实现（short-circuit）。
"""
import importlib.util
import math
import os
import sys
import time
import types
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import discover_b6 as D
import core

DEV = D.DEV
_CH = D.CH
SEEDS = D.SEEDS
V3 = D.V3


# ================================================================ timm 可选兜底
class LocalMlp(nn.Module):
    """与 timm.models.vision_transformer.Mlp 参数名/结构逐位一致。"""

    def __init__(self, in_features, hidden_features=None, out_features=None,
                 act_layer=nn.GELU, drop=0.0):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.drop1 = nn.Dropout(drop)
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop1(x)
        x = self.fc2(x)
        x = self.drop2(x)
        return x


TIM_M_AVAILABLE = importlib.util.find_spec("timm") is not None
if not TIM_M_AVAILABLE:
    _timm = types.ModuleType("timm")
    _tm = types.ModuleType("timm.models")
    _tvit = types.ModuleType("timm.models.vision_transformer")
    _tvit.Mlp = LocalMlp
    _timm.models = _tm
    _tm.vision_transformer = _tvit
    sys.modules.setdefault("timm", _timm)
    sys.modules.setdefault("timm.models", _tm)
    sys.modules.setdefault("timm.models.vision_transformer", _tvit)

METIS_AVAILABLE = importlib.util.find_spec("metis") is not None
if not METIS_AVAILABLE:
    _metis = types.ModuleType("metis")
    _metis.part_graph = lambda *a, **k: (None, None)
    sys.modules.setdefault("metis", _metis)

# PatchTST 依赖的纯 import 级可选库（实际前向不触发这些分支）
if importlib.util.find_spec("reformer_pytorch") is None:
    _rp = types.ModuleType("reformer_pytorch")
    _rp.LSHSelfAttention = nn.Module
    sys.modules.setdefault("reformer_pytorch", _rp)
if importlib.util.find_spec("einops") is None:
    _ein = types.ModuleType("einops")

    def _no_rearrange(x, *a, **k):
        raise NotImplementedError("einops.rearrange 未使用（PatchTST FullAttention 路径不触发）")

    def _no_repeat(x, *a, **k):
        raise NotImplementedError("einops.repeat 未使用（PatchTST FullAttention 路径不触发）")

    _ein.rearrange = _no_rearrange
    _ein.repeat = _no_repeat
    sys.modules.setdefault("einops", _ein)

# 显式构造 models / layers / utils 命名空间包，避免两个官方仓库同名包冲突
def _mkpkg(name, paths):
    if name in sys.modules:
        return sys.modules[name]
    m = types.ModuleType(name)
    m.__path__ = [p for p in paths if os.path.isdir(p)]
    sys.modules[name] = m
    return m


_mkpkg("models", [os.path.join(D.S2T_REPO, "models"),
                  os.path.join(D.W5K_REPO, "models")])
_mkpkg("layers", [os.path.join(D.W5K_REPO, "layers")])
_mkpkg("utils", [os.path.join(D.S2T_REPO, "utils")])

if D.S2T_REPO not in sys.path:
    sys.path.insert(0, D.S2T_REPO)
from models.S2Transformer import Model as OffModel, WindowAttBlock as OffBlock  # noqa: E402
from models.Attention import Attention as OffAttention                       # noqa: E402
from utils.graph_algo import calculate_eigenvector                           # noqa: E402


# ================================================================ 球谐基
def real_sh_basis(lat, lon, L=3):
    """l=0..3, m=-l..l 共 16 阶实球谐基（标准正交归一，Condon-Shortley）。

    λ(余纬)=π/2−lat_rad, φ=lon_rad；Y00=1/sqrt(4π)=0.282095，与官方 embedded_lonlat 口径一致。
    """
    from scipy.special import lpmv
    theta = np.deg2rad(90.0 - np.asarray(lat, np.float64))
    phi = np.deg2rad(np.asarray(lon, np.float64))
    x = np.cos(theta)
    cols = []
    for l in range(L + 1):
        for m in range(-l, l + 1):
            mm = abs(m)
            P = lpmv(mm, l, x)
            norm = math.sqrt((2 * l + 1) / (4 * math.pi)
                             * math.factorial(l - mm) / math.factorial(l + mm))
            if m < 0:
                y = math.sqrt(2.0) * norm * P * np.sin(mm * phi)
            elif m == 0:
                y = norm * P
            else:
                y = math.sqrt(2.0) * norm * P * np.cos(mm * phi)
            cols.append(y)
    return np.stack(cols, 1).astype(np.float32)


# ================================================================ 图结构
class GraphBundle:
    pass


def _balanced_spectral_partition(adj, P, seed=2025):
    """确定性等规模谱划分（metis 缺失时回退）：谱嵌入 + KMeans + 平衡修复。"""
    from sklearn.cluster import KMeans
    N = adj.shape[0]
    q = N // P
    emb = calculate_eigenvector(adj, min(P + 1, N))
    emb = np.real(emb)[:, 1:P + 1]
    emb = emb / (emb.std(0, keepdims=True) + 1e-9)
    km = KMeans(n_clusters=P, random_state=seed, n_init=10).fit(emb)
    labels = km.labels_.astype(np.int64)
    # 平衡修复：超额簇把离质心最远点迁移到最近的低额簇
    centers = {p: km.cluster_centers_[p].copy() for p in range(P)}
    for p in range(P):
        if (labels == p).any():
            centers[p] = emb[labels == p].mean(0)
    guard = 0
    while guard < 10000:
        guard += 1
        sizes = np.bincount(labels, minlength=P)
        over = [p for p in range(P) if sizes[p] > q]
        under = [p for p in range(P) if sizes[p] < q]
        if not over:
            break
        o = over[0]
        idx = np.flatnonzero(labels == o)
        dist = np.linalg.norm(emb[idx] - centers[o], axis=1)
        move = int(idx[np.lexsort((idx, -dist))[0]])
        u = min(under, key=lambda k: np.linalg.norm(emb[move] - centers[k]))
        labels[move] = u
        if (labels == o).any():
            centers[o] = emb[labels == o].mean(0)
        centers[u] = emb[labels == u].mean(0)
    sizes = np.bincount(labels, minlength=P)
    assert sizes.min() == q and sizes.max() == q, sizes
    patch = np.stack([np.sort(np.flatnonzero(labels == p)) for p in range(P)])
    return patch, labels


def build_graph_bundle(hub, P=10, seed=2025):
    N = hub.N
    lat = hub.lat.cpu().numpy().astype(np.float64)
    lon = hub.lon.cpu().numpy().astype(np.float64)
    Dm = np.asarray(hub.D, np.float64)
    valid = Dm[~np.eye(N, dtype=bool)]
    sigma = float(np.std(valid))
    A = np.exp(-(Dm ** 2) / (sigma ** 2 + 1e-12))
    A[A < 0.1] = 0.0
    np.fill_diagonal(A, 0.0)
    A = np.maximum(A, A.T)

    if METIS_AVAILABLE:
        try:
            from utils.graph_algo import adjacency_matrix_to_dict, partition_patch
            g = adjacency_matrix_to_dict(A)
            patch_t = partition_patch(P, 1, g, A)
            patch = patch_t.cpu().numpy().astype(np.int64)
            method = "official_metis"
        except Exception as e:  # noqa: BLE001
            patch, _ = _balanced_spectral_partition(A, P, seed)
            method = f"fallback_spectral({type(e).__name__})"
    else:
        patch, _ = _balanced_spectral_partition(A, P, seed)
        method = "fallback_spectral_kmeans"

    q = patch.shape[1]
    intra = np.zeros((P, q, q), np.float32)
    for p in range(P):
        intra[p] = A[np.ix_(patch[p], patch[p])]
        np.fill_diagonal(intra[p], 1.0)
    inter = np.ones((P, P), np.float32)
    for i in range(P):
        for j in range(P):
            if i != j:
                inter[i, j] = float(A[np.ix_(patch[i], patch[j])].max())
    # 记录割边统计
    cut = 0.0
    for p in range(P):
        mask = np.ones(N, bool)
        mask[patch[p]] = False
        cut += float(A[np.ix_(patch[p], np.flatnonzero(mask))].sum())
    sizes = np.bincount(patch.ravel(), minlength=N)
    used = sorted({int(x) for x in patch.ravel()})
    assert len(used) == N, (len(used), N)
    assert all((patch == i).sum() >= 1 for i in range(N)), "节点缺失"

    b = GraphBundle()
    b.lat, b.lon, b.N = lat, lon, N
    b.adj = A
    b.sigma = sigma
    b.node_feature = calculate_eigenvector(A, 48)
    b.node_feature = np.real(b.node_feature).astype(np.float32)
    b.lonlat = real_sh_basis(lat, lon)
    b.patch = patch.astype(np.int64)
    b.intra = intra
    b.inter = inter
    b.meta = dict(partition_method=method, metis_available=bool(METIS_AVAILABLE),
                  P=int(P), subgraph_size=[int(v) for v in np.bincount(
                      np.repeat(np.arange(P), q), minlength=P)],
                  patch=patch.tolist(), sigma_km=sigma,
                  cut_weight_total=cut,
                  n_edges_adj=int((A > 0).sum() // 2),
                  node_feature_shape=list(b.node_feature.shape),
                  lonlat_shape=list(b.lonlat.shape))
    return b


# ================================================================ 官方块（仅增量注入 rel）
def _attn_forward(mod, x, mask, bias, capture=None):
    B, N, C = x.shape
    qkv = mod.qkv(x).reshape(B, N, 3, mod.num_heads, mod.head_dim).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(0)
    q, k = mod.q_norm(q), mod.k_norm(k)
    attn_bias = bias.clone()
    if mask is not None:
        attn_bias = attn_bias.masked_fill(mask.logical_not(), float("-inf"))
    w = (q @ k.transpose(-2, -1)) * mod.scale + attn_bias
    w = torch.softmax(w.float(), dim=-1).to(q.dtype)
    if capture is not None:
        capture.append(w.detach().float().mean(1))       # 头平均 [B,N,N]
    if mod.training:
        w = torch.dropout(w, mod.attn_drop.p, train=True)
    out = w @ v
    out = out.transpose(1, 2).reshape(B, N, C)
    return mod.proj_drop(mod.proj(out))


class S2TWindowAttBlock(OffBlock):
    """官方 WindowAttBlock + 零参数可靠度折扣；rel=None 时逐比特等价官方实现。"""

    def forward(self, x, patch, attn_mask, attn_bias, patch_attn_bias,
                rel=None, eps=0.05, capture=None, node_num=999999):
        B, T, _, Dm = x.shape
        zero = torch.zeros((B, T, 1, Dm), device=x.device, dtype=x.dtype)
        x = torch.cat((x, zero), dim=2)
        patch_x = x[:, :, patch, :]
        B, T, P, N, Dm = patch_x.shape

        use_rel = rel is not None and not bool(torch.all(rel >= 1.0 - 1e-12))
        if use_rel:
            rp = rel[:, patch]                                   # [B,P,N]
            real = (patch != node_num)                           # 占位（本实验无填充）
            w = rp + eps
            if (~real).any():
                rbar = (rp * real).sum(-1) / real.sum(-1).clamp_min(1)
                w = torch.where((~real)[None], (rbar + eps)[..., None], w)
            wn = w / w.sum(-1, keepdim=True).clamp_min(1e-12)
        else:
            wn = None

        qkv = self.snorm1(patch_x.reshape(B * T * P, N, Dm))

        am = attn_mask.clone()
        torch.diagonal(am, dim1=1, dim2=2).fill_(1)
        am = am.unsqueeze(0).expand(B, -1, -1, -1).reshape(B * P, N, N).unsqueeze(1).bool()
        ab = attn_bias.unsqueeze(0).expand(B, -1, -1, -1)
        if use_rel:
            ab = ab + torch.log(rp.clamp_min(0) + eps)[:, :, None, :]
        ab = ab.reshape(B * P, N, N).unsqueeze(1).float()

        cap_s = [] if capture is not None else None
        s = _attn_forward(self.sattn, qkv, am, ab, capture=cap_s)
        patch_x = patch_x + s.reshape(B, T, P, N, Dm)
        patch_x = patch_x + self.smlp(self.snorm2(patch_x))

        if wn is None:
            pooled = patch_x.mean(dim=-2)
        else:
            pooled = (patch_x * wn[:, None, :, :, None]).sum(-2)
        p = self.nnorm1(pooled.squeeze(1))

        if use_rel:
            rbar = rp.mean(-1)                                   # [B,P]
            pab = patch_attn_bias.unsqueeze(0).expand(B, -1, -1)
            pab = pab + torch.log(rbar.clamp_min(0) + eps)[:, None, :]
        else:
            pab = patch_attn_bias.unsqueeze(0).expand(B, -1, -1)
        cap_n = [] if capture is not None else None
        p = p + _attn_forward(self.nattn, p, None,
                              pab.reshape(B, P, P).unsqueeze(1).float(), capture=cap_n)
        p = p + self.nmlp(self.nnorm2(p))
        p = p.unsqueeze(-2).repeat(1, 1, N, 1).unsqueeze(1)
        z = torch.cat([patch_x, p], dim=4)
        patch_x = F.relu(self.fuse_lin(z)) + patch_x

        x = x.clone()
        x[:, :, patch, :] = patch_x
        x = x[:, :, :-1, :]
        if capture is not None:
            capture.append(dict(intra=cap_s[0], inter=cap_n[0]))
        return x


# ================================================================ 官方模型（参数化）
class S2TModel(OffModel):
    """与官方 Model 参数结构逐位一致，仅参数化 node_num/lonlat 并修复设备/就地 bug。"""

    def __init__(self, config, node_feature, device, patch, intra_adj_mx,
                 inter_adj_mx, node_num, lonlat_emb, layers=2, input_dims=768,
                 node_dims=48, tod=25, dow=8, moy=13, dom=32,
                 tod_dims=32, dow_dims=32, moy_dims=32, dom_dims=32):
        nn.Module.__init__(self)
        self.node_num = int(node_num)
        self.horizon = int(config.pred_len)
        self.seq_len = int(config.seq_len)
        self.device = device
        self.input_st_fc = nn.Conv2d(1, input_dims, kernel_size=(1, self.seq_len),
                                     stride=(1, self.seq_len), bias=True)
        self.month_in_year_emb = nn.Parameter(torch.empty(moy, moy_dims))
        self.day_in_month_emb = nn.Parameter(torch.empty(dom, dom_dims))
        self.time_in_day_emb = nn.Parameter(torch.empty(tod, tod_dims))
        self.day_in_week_emb = nn.Parameter(torch.empty(dow, dow_dims))
        for prm in (self.month_in_year_emb, self.day_in_month_emb,
                    self.time_in_day_emb, self.day_in_week_emb):
            nn.init.xavier_uniform_(prm)
        self.register_buffer("node_emb", torch.tensor(node_feature, dtype=torch.float32))
        self.lonlat_weight = nn.Parameter(torch.zeros(16), requires_grad=True)
        self.register_buffer("lonlat_emb", torch.tensor(lonlat_emb, dtype=torch.float32))
        node_dims = self.node_emb.shape[-1]
        dims = input_dims + node_dims + moy_dims + dom_dims + tod_dims + dow_dims + 16
        self.spa_encoder = nn.ModuleList(
            [S2TWindowAttBlock(dims, 8, mlp_ratio=1) for _ in range(layers)])
        p = torch.as_tensor(np.asarray(patch), dtype=torch.long)
        self.register_buffer("patch_tensor", p)
        self.register_buffer("intra_adj_mx", torch.as_tensor(np.asarray(intra_adj_mx),
                                                             dtype=torch.float32))
        self.register_buffer("inter_adj_mx", torch.as_tensor(np.asarray(inter_adj_mx),
                                                             dtype=torch.float32))
        self.learnable_scalar = nn.Parameter(torch.zeros(self.node_num + 1))
        self.patch_learnable_scalar = nn.Parameter(torch.zeros(p.shape[0]))
        self.regression_conv = nn.Conv2d(dims, self.horizon, kernel_size=(1, 1), bias=True)

    def embedding(self, x, te):
        b, t, n, _ = x.shape
        input_data = self.input_st_fc(x.transpose(1, 3)).transpose(1, 3)
        m = te[:, -input_data.shape[1]:, :, 0].long()
        d = te[:, -input_data.shape[1]:, :, 1].long()
        td = te[:, -input_data.shape[1]:, :, 3].long()
        dw = te[:, -input_data.shape[1]:, :, 2].long()
        input_data = torch.cat([input_data, self.month_in_year_emb[m]], -1)
        input_data = torch.cat([input_data, self.day_in_month_emb[d]], -1)
        input_data = torch.cat([input_data, self.time_in_day_emb[td]], -1)
        input_data = torch.cat([input_data, self.day_in_week_emb[dw]], -1)
        tt = input_data.shape[1]
        node_emb = self.node_emb.unsqueeze(0).unsqueeze(1).expand(b, tt, -1, -1)
        input_data = torch.cat([input_data, node_emb], -1)
        lonlat = (self.lonlat_emb * self.lonlat_weight.float()).unsqueeze(0).unsqueeze(1)
        lonlat = lonlat.expand(b, tt, -1, -1)
        return torch.cat([input_data, lonlat], -1)

    def forward(self, x_enc, x_mark_enc, x_dec=None, x_mark_dec=None,
                rel=None, eps=0.05, capture=None):
        x_enc = x_enc.unsqueeze(-1)
        x_mark_enc = x_mark_enc.unsqueeze(2).expand(
            -1, -1, x_enc.shape[2], -1).long()
        rex = self.embedding(x_enc, x_mark_enc)
        for i, block in enumerate(self.spa_encoder):
            patch = self.patch_tensor
            pm = (patch != self.node_num).float().unsqueeze(-1)
            am = torch.matmul(pm, pm.transpose(-1, -2)).int()
            intra = self.intra_adj_mx * self.learnable_scalar[patch].unsqueeze(-1)
            inter = self.inter_adj_mx * self.patch_learnable_scalar.unsqueeze(-1)
            rex = block(rex, patch, am, intra.clone(), inter.clone(),
                        rel=rel, eps=eps, capture=capture, node_num=self.node_num)
        pred_y = self.regression_conv(rex.permute(0, 3, 2, 1))
        pred_y = pred_y.squeeze(-1)
        pred_y = pred_y.reshape(pred_y.shape[0], -1, 1, pred_y.shape[2]).permute(0, 3, 1, 2)
        pred_y = pred_y.squeeze(-1).permute(0, 2, 1)
        return pred_y


# ================================================================ 时间特征 / 批构造
_TCACHE = {}


def time_tables(hub, t0="2014-01-01"):
    if t0 not in _TCACHE:
        import pandas as pd
        dt = pd.date_range(t0, periods=hub.T, freq="h")
        _TCACHE[t0] = dict(month=dt.month.values.astype(np.int64),
                           day=dt.day.values.astype(np.int64),
                           weekday=dt.weekday.values.astype(np.int64),
                           hour=dt.hour.values.astype(np.int64))
    return _TCACHE[t0]


def make_batch(hub, hs, ch, stress=None, dur=12, with_y=True):
    hs = np.asarray(hs)
    hs_t = torch.as_tensor(hs, device=DEV, dtype=torch.long)
    hist = hs_t[:, None] + torch.arange(-47, 1, device=DEV)[None, :]
    x = hub.obs_causal_n[:, hist, ch].permute(1, 2, 0).contiguous()   # [B,48,N]
    if stress is not None and dur > 0:
        idx = torch.as_tensor(np.asarray(stress), device=DEV, dtype=torch.long)
        ref = x[:, -(dur + 1), idx]                                   # [B,ns]
        x[:, -dur:, idx] = ref[:, None, :]
    tt = time_tables(hub)
    marks = np.stack([tt["month"][hist.cpu().numpy()],
                      tt["day"][hist.cpu().numpy()],
                      tt["weekday"][hist.cpu().numpy()],
                      tt["hour"][hist.cpu().numpy()]], -1)
    marks = torch.as_tensor(marks, device=DEV, dtype=torch.long)
    mask_h = hub.mask[:, hist, :]                                     # [N,B,48,6]
    rel = mask_h.mean(-1).permute(1, 0, 2)[:, :, -12:].mean(-1)       # [B,N]
    if stress is not None and dur > 0:
        idx = torch.as_tensor(np.asarray(stress), device=DEV, dtype=torch.long)
        rel[:, idx] = 0.0
    out = dict(x=x, marks=marks, rel=rel)
    if with_y:
        fut = hs_t[:, None] + torch.arange(1, 25, device=DEV)[None, :]
        out["y"] = hub.obs_n[:, fut, ch].permute(1, 2, 0).contiguous()
        out["ym"] = (hub.mask[:, fut, ch] > 0.5).permute(1, 2, 0).float().contiguous()
        out["yp"] = hub.obs[:, fut, ch].permute(1, 2, 0).contiguous()
    return out


def masked_mse(pred, y, ym):
    return ((pred - y) ** 2 * ym).sum() / ym.sum().clamp_min(1.0)


# ================================================================ 训练
def _val(model, hub, hs, ch, mode, bs=128):
    model.eval()
    tot, wt = 0.0, 0.0
    with torch.no_grad():
        for i in range(0, len(hs), bs):
            b = make_batch(hub, hs[i:i + bs], ch)
            pred = model(b["x"], b["marks"], rel=b["rel"] if mode == "frozen" else None)
            s = float(b["ym"].sum())
            tot += float(masked_mse(pred, b["y"], b["ym"])) * s
            wt += s
    return tot / max(wt, 1e-9)


def train_official_s2t(hub, bundle, var, seed, epochs=20, bs=32, lr=1e-4,
                       patience=5, quick=False, log=print, curve_rows=None):
    ch = _CH[var]
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    cfg = SimpleNamespace(pred_len=24, seq_len=48)
    model = S2TModel(cfg, bundle.node_feature, DEV, bundle.patch,
                     bundle.intra, bundle.inter, hub.N, bundle.lonlat).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    hs_tr = hub.h_tr[:512] if quick else hub.h_tr
    hs_va = hub.h_va[:64] if quick else hub.h_va
    n = len(hs_tr)
    steps = int(math.ceil(n / bs))
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * steps))
    rng = np.random.default_rng(seed)
    best = (1e18, None, -1)
    bad = 0
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(n)
        run, cnt = 0.0, 0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            b = make_batch(hub, hs_tr[idx], ch)
            pred = model(b["x"], b["marks"])
            loss = masked_mse(pred, b["y"], b["ym"])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()
            run += float(loss)
            cnt += 1
        vl = _val(model, hub, hs_va, ch, "orig")
        if vl < best[0]:
            best = (vl, {k: v.detach().clone() for k, v in model.state_dict().items()}, ep)
            bad = 0
        else:
            bad += 1
        row = dict(model_family="official_s2t", variable=var, seed=int(seed),
                   epoch=int(ep), train_mse=run / max(cnt, 1), val_mse=vl,
                   lr=float(opt.param_groups[0]["lr"]), epoch_time_s=float(time.time() - t0),
                   gpu_mem_mb=float(torch.cuda.max_memory_allocated() / 1e6)
                   if torch.cuda.is_available() else 0.0, best_epoch=int(best[2]),
                   params=int(sum(p.numel() for p in model.parameters())))
        if curve_rows is not None:
            curve_rows.append(row)
        log(f"    [S2T {var} s{seed}] ep{ep:02d} train {run/max(cnt,1):.5f} "
            f"val {vl:.5f} bad {bad}")
        if bad >= patience:
            break
    model.load_state_dict(best[1])
    model.eval()
    payload = dict(state=best[1], best_epoch=int(best[2]), best_val=float(best[0]),
                   variable=var, seed=int(seed), arch="official_s2t",
                   params=int(sum(p.numel() for p in model.parameters())))
    path = os.path.join(D.CKPT, f"official_s2t_{var}_{seed}.pt")
    torch.save(payload, path)
    log(f"    [S2T {var} s{seed}] best_ep {best[2]} val {best[0]:.5f} -> {os.path.basename(path)}")
    return model, payload


def load_official_s2t(hub, bundle, var, seed):
    cfg = SimpleNamespace(pred_len=24, seq_len=48)
    model = S2TModel(cfg, bundle.node_feature, DEV, bundle.patch,
                     bundle.intra, bundle.inter, hub.N, bundle.lonlat).to(DEV)
    payload = torch.load(os.path.join(D.CKPT, f"official_s2t_{var}_{seed}.pt"),
                         map_location=DEV)
    model.load_state_dict(payload["state"], strict=True)
    model.eval()
    return model, payload


# ================================================================ 推理
@torch.no_grad()
def predict(hub, model, hs, var, stress=None, dur=12, mode="orig", eps=0.05, bs=128):
    ch = _CH[var]
    preds, yps, yms, rels = [], [], [], []
    model.eval()
    hs = np.asarray(hs)
    for i in range(0, len(hs), bs):
        b = make_batch(hub, hs[i:i + bs], ch, stress, dur)
        pred = model(b["x"], b["marks"],
                     rel=b["rel"] if mode == "frozen" else None, eps=eps)
        mu = hub.mean[:, ch][None, None, :]
        sd = hub.std[:, ch][None, None, :]
        preds.append((pred * sd + mu).float().cpu().numpy())
        yps.append(b["yp"].float().cpu().numpy())
        yms.append(b["ym"].float().cpu().numpy())
        rels.append(b["rel"].float().cpu().numpy())
    return dict(pred=np.concatenate(preds), yp=np.concatenate(yps),
                ym=np.concatenate(yms), rel=np.concatenate(rels))


@torch.no_grad()
def predict_capture(hub, model, hs, var, stress=None, dur=12, eps=0.05, bs=64):
    """抽取两层 sattn/nattn 头平均注意力（TMP & SLP Property 1 审计）。"""
    ch = _CH[var]
    out = []
    model.eval()
    hs = np.asarray(hs)
    for i in range(0, len(hs), bs):
        b = make_batch(hub, hs[i:i + bs], ch, stress, dur)
        caps = []
        _ = model(b["x"], b["marks"], rel=b["rel"], eps=eps, capture=caps)
        out.append((b["rel"].float().cpu().numpy(), caps))
    # 拼接
    rel = np.concatenate([o[0] for o in out], 0)
    layers = []
    for li in range(len(out[0][1])):
        intra = np.concatenate([o[1][li]["intra"].cpu().numpy() for o in out], 0)
        inter = np.concatenate([o[1][li]["inter"].cpu().numpy() for o in out], 0)
        layers.append(dict(intra=intra, inter=inter))
    return dict(rel=rel, layers=layers)


if __name__ == "__main__":
    import json
    hub = core.DataHub()
    b = build_graph_bundle(hub)
    print(json.dumps({k: v for k, v in b.meta.items() if k != "patch"},
                     ensure_ascii=False, indent=2))
    cfg = SimpleNamespace(pred_len=24, seq_len=48)
    m = S2TModel(cfg, b.node_feature, DEV, b.patch, b.intra, b.inter, hub.N, b.lonlat)
    print("params", sum(p.numel() for p in m.parameters()))
    print("state keys", len(m.state_dict()))
