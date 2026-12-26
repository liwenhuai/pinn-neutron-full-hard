# net2d_4region_char.py
# 【v2】新增特征投影真空约束 vacuum_mode='char'（与 net3d v3 同构），IE 保留作对照
# 2D Node Network Bilinear Interpolation Hard Constraint
# Updated: 
#   1. Inclusion-Exclusion principle for vacuum BC corner handling
#   2. On-demand reflection evaluation to minimize computation graph depth
#   3. Autograd-safe scatter operations
#   4. Smoother angle indicators (eps=0.01)

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp
import numpy as np


class FourierEmbedding2D(nn.Module):
    def __init__(self, in_dim=4, fourier_dim=64, sigma=1.0):
        super().__init__()
        self.register_buffer('B', torch.randn(in_dim, fourier_dim // 2) * sigma)

    def forward(self, x):
        if x.dim() == 1:
            x = x.unsqueeze(-1)
        x_proj = 2 * np.pi * (x @ self.B)
        return torch.cat([torch.sin(x_proj), torch.cos(x_proj)], dim=-1)


class SingleRegionNet(nn.Module):
    """Independent network for each region (soft constraint)."""
    def __init__(self, fourier_dim=64, n_hidden=256, n_layers=5, sigma=1.0, use_checkpoint=False):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.embed = FourierEmbedding2D(4, fourier_dim, sigma=sigma)
        layers = []
        d = fourier_dim
        for _ in range(n_layers):
            layers.extend([nn.Linear(d, n_hidden), nn.Tanh()])
            d = n_hidden
        self.backbone = nn.Sequential(*layers)
        self.head = nn.Linear(n_hidden, 1)

    def _forward_impl(self, x, y, mu_x, mu_y):
        inp = torch.stack([x, y, mu_x, mu_y], dim=-1)
        feat = self.embed(inp)
        hidden = self.backbone(feat)
        raw = self.head(hidden).squeeze(-1)
        return F.softplus(raw)

    def forward(self, x, y, mu_x, mu_y):
        if self.use_checkpoint and self.training:
            return cp.checkpoint(self._forward_impl, x, y, mu_x, mu_y, use_reentrant=False)
        return self._forward_impl(x, y, mu_x, mu_y)


class SingleNodeNet(nn.Module):
    """Independent network for each node (hard constraint)."""
    def __init__(self, fourier_dim=64, n_hidden=256, n_layers=5, sigma=1.0, use_checkpoint=False):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.embed = FourierEmbedding2D(4, fourier_dim, sigma=sigma)
        layers = []
        d = fourier_dim
        for _ in range(n_layers):
            layers.extend([nn.Linear(d, n_hidden), nn.Tanh()])
            d = n_hidden
        self.backbone = nn.Sequential(*layers)
        self.head = nn.Linear(n_hidden, 1)

    def _forward_impl(self, x, y, mu_x, mu_y):
        inp = torch.stack([x, y, mu_x, mu_y], dim=-1)
        feat = self.embed(inp)
        hidden = self.backbone(feat)
        raw = self.head(hidden).squeeze(-1)
        return F.softplus(raw)

    def forward(self, x, y, mu_x, mu_y):
        if self.use_checkpoint and self.training:
            return cp.checkpoint(self._forward_impl, x, y, mu_x, mu_y, use_reentrant=False)
        return self._forward_impl(x, y, mu_x, mu_y)


class SoftInterfaceNet2D(nn.Module):
    """Soft constraint version: Independent network per region."""
    def __init__(self, x_end, y_end, interfaces_x, interfaces_y, fourier_dim=64, n_hidden=256,
                 n_layers=5, sigma=1.0, use_checkpoint=False):
        super().__init__()
        self.x_end = float(x_end)
        self.y_end = float(y_end)
        self.interfaces_x = sorted([float(v) for v in interfaces_x]) if interfaces_x else []
        self.interfaces_y = sorted([float(v) for v in interfaces_y]) if interfaces_y else []
        self.n_regions_x = len(self.interfaces_x) + 1
        self.n_regions_y = len(self.interfaces_y) + 1
        self.n_regions = self.n_regions_x * self.n_regions_y

        self.register_buffer('interfaces_x_tensor', torch.tensor(self.interfaces_x, dtype=torch.float32))
        self.register_buffer('interfaces_y_tensor', torch.tensor(self.interfaces_y, dtype=torch.float32))

        self.region_nets = nn.ModuleList([
            SingleRegionNet(
                fourier_dim=fourier_dim, n_hidden=n_hidden, n_layers=n_layers,
                sigma=sigma, use_checkpoint=use_checkpoint
            ) for _ in range(self.n_regions)
        ])

    @property
    def shared_net(self):
        return self

    def _region_idx(self, x, y):
        if len(self.interfaces_x) > 0:
            idx_x = torch.searchsorted(self.interfaces_x_tensor, x, side='left')
        else:
            idx_x = torch.zeros_like(x, dtype=torch.long)
        if len(self.interfaces_y) > 0:
            idx_y = torch.searchsorted(self.interfaces_y_tensor, y, side='left')
        else:
            idx_y = torch.zeros_like(y, dtype=torch.long)
        return idx_x * self.n_regions_y + idx_y

    def forward(self, x, y, mu_x, mu_y, keff=None, phi_old_interp=None):
        rid = self._region_idx(x, y)
        all_out = []
        for net in self.region_nets:
            all_out.append(net(x, y, mu_x, mu_y))
        all_out = torch.stack(all_out, dim=1)
        return all_out.gather(1, rid.unsqueeze(1)).squeeze(1)


class HardInterfaceNet2D(nn.Module):
    """Hard constraint version using Node Networks and Bilinear Interpolation.

    Vacuum BC correction uses Inclusion-Exclusion principle.
    Reflective BC blending uses on-demand evaluation to minimize graph depth.
    """
    def __init__(self, x_end, y_end, interfaces_x, interfaces_y, bc_left, bc_right, bc_bottom, bc_top,
                 sigma_t, sigma_s, nu_sigma_f, bc_mode='all_hard_buffer', delta=0.05,
                 fourier_dim=64, n_hidden=256, n_layers=5, sigma=1.0, use_checkpoint=False,
                 vacuum_mode='ie', vacuum_char_T=None):
        super().__init__()
        self.x_end = float(x_end)
        self.y_end = float(y_end)
        self.interfaces_x = sorted([float(v) for v in interfaces_x]) if interfaces_x else []
        self.interfaces_y = sorted([float(v) for v in interfaces_y]) if interfaces_y else []

        self.bc_mode = bc_mode
        self.bc_left = bc_left
        self.bc_right = bc_right
        self.bc_bottom = bc_bottom
        self.bc_top = bc_top
        self.delta = float(delta)

        # 【v2】真空约束模式：'ie' = Inclusion-Exclusion 正交投影（原方案）；
        #       'char' = 特征投影 + 光程解析衰减（沿 -Ω 回溯首碰面，单项修正）
        assert vacuum_mode in ('ie', 'char'), f"vacuum_mode 仅支持 'ie'/'char'，收到 {vacuum_mode}"
        self.vacuum_mode = vacuum_mode
        if vacuum_char_T is None:
            vacuum_char_T = 1e-3 * min(self.x_end, self.y_end)
        self.vacuum_char_T = float(vacuum_char_T)

        self.register_buffer('sigma_t', torch.tensor(sigma_t, dtype=torch.float32))
        self.register_buffer('sigma_s', torch.tensor(sigma_s, dtype=torch.float32))
        self.register_buffer('nu_sigma_f', torch.tensor(nu_sigma_f, dtype=torch.float32))
        self.register_buffer('interfaces_x_tensor', torch.tensor(self.interfaces_x, dtype=torch.float32))
        self.register_buffer('interfaces_y_tensor', torch.tensor(self.interfaces_y, dtype=torch.float32))

        nodes_x = [0.0] + self.interfaces_x + [self.x_end]
        nodes_y = [0.0] + self.interfaces_y + [self.y_end]
        self.n_nodes_x = len(nodes_x)
        self.n_nodes_y = len(nodes_y)
        self.n_nodes = self.n_nodes_x * self.n_nodes_y

        self.register_buffer('nodes_x_tensor', torch.tensor(nodes_x, dtype=torch.float32))
        self.register_buffer('nodes_y_tensor', torch.tensor(nodes_y, dtype=torch.float32))

        self.node_nets = nn.ModuleList([
            SingleNodeNet(
                fourier_dim=fourier_dim, n_hidden=n_hidden, n_layers=n_layers,
                sigma=sigma, use_checkpoint=use_checkpoint
            ) for _ in range(self.n_nodes)
        ])

    @property
    def shared_net(self):
        return self

    def _get_grid_idx(self, x, y):
        if len(self.interfaces_x) > 0:
            idx_x = torch.searchsorted(self.interfaces_x_tensor, x, side='left')
        else:
            idx_x = torch.zeros_like(x, dtype=torch.long)
        if len(self.interfaces_y) > 0:
            idx_y = torch.searchsorted(self.interfaces_y_tensor, y, side='left')
        else:
            idx_y = torch.zeros_like(y, dtype=torch.long)
        return idx_x, idx_y

    def _forward_node_interp(self, x, y, mu_x, mu_y):
        """Bilinear interpolation of 4 corner node networks."""
        idx_x, idx_y = self._get_grid_idx(x, y)
        x0 = self.nodes_x_tensor[idx_x]
        x1 = self.nodes_x_tensor[idx_x + 1]
        y0 = self.nodes_y_tensor[idx_y]
        y1 = self.nodes_y_tensor[idx_y + 1]

        dx = x1 - x0 + 1e-12
        dy = y1 - y0 + 1e-12

        w_x0 = (x1 - x) / dx
        w_x1 = (x - x0) / dx
        w_y0 = (y1 - y) / dy
        w_y1 = (y - y0) / dy

        w00 = w_x0 * w_y0
        w10 = w_x1 * w_y0
        w01 = w_x0 * w_y1
        w11 = w_x1 * w_y1

        # 4 corner node indices
        nid_00 = idx_x * self.n_nodes_y + idx_y
        nid_10 = (idx_x + 1) * self.n_nodes_y + idx_y
        nid_01 = idx_x * self.n_nodes_y + (idx_y + 1)
        nid_11 = (idx_x + 1) * self.n_nodes_y + (idx_y + 1)

        # Evaluate all nodes and gather the 4 relevant corners
        all_out = []
        for net in self.node_nets:
            all_out.append(net(x, y, mu_x, mu_y))
        all_out = torch.stack(all_out, dim=1)  # [batch, n_nodes]

        out_00 = all_out.gather(1, nid_00.unsqueeze(1)).squeeze(1)
        out_10 = all_out.gather(1, nid_10.unsqueeze(1)).squeeze(1)
        out_01 = all_out.gather(1, nid_01.unsqueeze(1)).squeeze(1)
        out_11 = all_out.gather(1, nid_11.unsqueeze(1)).squeeze(1)

        psi = w00 * out_00 + w10 * out_10 + w01 * out_01 + w11 * out_11
        return psi

    def _hermite_weight(self, coord, face):
        """Standard Single Hermite: h(t) = (1-t)^2 * (1+2t) = 3t^2 - 2t^3"""
        if face == 'left':
            tau = torch.clamp(coord / self.delta, 0.0, 1.0)
        elif face == 'right':
            tau = torch.clamp((self.x_end - coord) / self.delta, 0.0, 1.0)
        elif face == 'bottom':
            tau = torch.clamp(coord / self.delta, 0.0, 1.0)
        elif face == 'top':
            tau = torch.clamp((self.y_end - coord) / self.delta, 0.0, 1.0)
        return (1.0 - tau) ** 2 * (1.0 + 2.0 * tau)

    def _compute_vacuum_g(self, x, y, mu_x, mu_y):
        """真空修正分发器：vacuum_mode='ie' 走 IE 方案；'char' 走特征投影方案。"""
        if self.vacuum_mode == 'char':
            return self._compute_vacuum_g_char(x, y, mu_x, mu_y)
        return self._compute_vacuum_g_ie(x, y, mu_x, mu_y)

    def _compute_vacuum_g_char(self, x, y, mu_x, mu_y):
        """【v2】特征投影真空修正：沿 -Ω 回溯首次碰到的真空面，单项解析衰减。

        数学形式（对每个真空面 f）：
            t_f   = (x_a - v_f) / μ_a        —— 沿射线回溯到面 f 的距离（t>=0 且入射为候选）
            x_b^f = x - t_f Ω                —— 特征投影点（仍在面 f 上）
            w_f   = softmax(-t_f / T)        —— 光滑最小：选取首次碰到的面
            g     = -Σ_f  w_f · I_f · exp(-τ_f) · ψ_NN(x_b^f, Ω)
            τ_f   = ∫_0^{t_f} Σ_t(x - sΩ) ds —— 按材料界面分段精确积分的光程

        理论性质（与 3D 版相同）：
          - 边界精确：点在面 f 上时 t_f=0 ⇒ x_b=x、τ=0、Σw=1 ⇒ g=-ψ ⇒ ψ_out≡0；
            角点处多个 t=0 的入射分支投影点相同、等值混合，精确性自动成立，
            无需 Inclusion-Exclusion 二阶角项；
          - 出射面排除在候选集之外（否则角点处 t=0 并列破坏归一性）；
          - 切换面（t_f = t_g）上两分支投影点与光程严格相等 ⇒ C0 连续，
            softmax 光滑化不引入等值误差，仅消除导数折痕；
          - 权重 exp(-τ_f) 即边界层渐近解的解析衰减，人工 δ 参数消失；
          - τ_f 沿路径分段积分，关于点位置连续 ⇒ 修正在材料界面上连续。
        """
        ind_eps = 0.001      # 入射指示光滑化（求积方向余弦远离 0，完全饱和）
        T = self.vacuum_char_T
        w_cut = 1e-4         # 活跃点截断阈值
        NEG_BIG = 1e30

        coords = (x, y)
        mus = (mu_x, mu_y)
        ends = (self.x_end, self.y_end)
        bcs = ((self.bc_left, self.bc_right),
               (self.bc_bottom, self.bc_top))

        # (axis, val, s)：s=+1 上端面（法向 +a），s=-1 下端面（法向 -a）
        faces = []
        for a in range(2):
            if bcs[a][0] == 'V':
                faces.append((a, 0.0, -1.0))
            if bcs[a][1] == 'V':
                faces.append((a, float(ends[a]), 1.0))
        if not faces:
            return torch.zeros_like(x)
        nF = len(faces)

        xa = torch.stack([coords[f[0]] for f in faces])             # (F, N)
        mua = torch.stack([mus[f[0]] for f in faces])               # (F, N)
        val = torch.tensor([f[1] for f in faces], dtype=x.dtype,
                           device=x.device).unsqueeze(1)            # (F, 1)
        sgn = torch.tensor([f[2] for f in faces], dtype=x.dtype,
                           device=x.device).unsqueeze(1)            # (F, 1)

        I_inc = torch.sigmoid(-sgn * mua / ind_eps)                 # (F, N) 入射指示
        mu_safe = torch.where(mua.abs() < 1e-6,
                              torch.full_like(mua, 1e-6), mua)
        t_raw = (xa - val) / mu_safe                                # (F, N) 回溯距离
        # 候选面必须同时满足：(i) t>=0（t=0 即点在面上）；(ii) 对该面入射。
        # 出射面必须排除在 softmax 分权之外——否则角点 t=0 并列时
        # 出射面稀释归一性（Σcoef<1，面上不归零）。
        incoming = (I_inc > 0.5)
        t_cand = torch.where((t_raw > -1e-9) & incoming,
                             torch.clamp(t_raw, min=0.0),
                             torch.full_like(t_raw, NEG_BIG))

        # 光滑最小面选择（等值分支严格等值 ⇒ 不破坏精确性）
        logits = -t_cand / T
        logits = logits - logits.max(dim=0, keepdim=True).values    # 数值稳定
        w_sel = torch.softmax(logits, dim=0)                        # (F, N)

        # 光程 τ = ∫_0^{t_f} Σ_t(x - sΩ) ds：按界面平面沿射线分段精确积分。
        # τ 关于点位置连续（Σ_t 跳变被路径积分平滑），保证 g 在材料界面连续。
        plane_lists = (self.interfaces_x, self.interfaces_y)
        t_valid = torch.where(t_cand < 0.5 * NEG_BIG, t_cand,
                              torch.zeros_like(t_cand))             # (F, N)
        events = [torch.zeros_like(t_valid), t_valid]
        for a in range(2):
            xa_axis = torch.stack([coords[a] for _ in faces])       # (F, N) 该轴坐标
            mua_axis = torch.stack([mus[a] for _ in faces])         # (F, N) 该轴方向余弦
            mua_safe2 = torch.where(mua_axis.abs() < 1e-6,
                                    torch.full_like(mua_axis, 1e-6), mua_axis)
            for c in plane_lists[a]:
                s_c = (xa_axis - float(c)) / mua_safe2              # (F, N) 射线到界面距离
                s_c = torch.clamp(s_c, min=0.0)
                s_c = torch.minimum(s_c, t_valid)                   # 截断到 [0, t_f]
                events.append(s_c)
        ev = torch.stack(events, dim=-1).sort(dim=-1).values        # (F, N, K)
        seg_len = ev[..., 1:] - ev[..., :-1]                        # (F, N, K-1)
        seg_mid = ev[..., :-1] + 0.5 * seg_len

        # 各段中点坐标 → 所在区域 → Σ_t（区域索引与 _region_idx 同序）
        X_mid = x.unsqueeze(0).unsqueeze(-1) - seg_mid * mu_x.unsqueeze(0).unsqueeze(-1)
        Y_mid = y.unsqueeze(0).unsqueeze(-1) - seg_mid * mu_y.unsqueeze(0).unsqueeze(-1)
        ix, iy = self._get_grid_idx(
            X_mid.reshape(-1).clamp(0.0, self.x_end),
            Y_mid.reshape(-1).clamp(0.0, self.y_end))
        rid_seg = ix * (self.n_nodes_y - 1) + iy
        sig_seg = self.sigma_t[rid_seg].view_as(seg_len)            # (F, N, K-1)
        tau = (sig_seg * seg_len).sum(dim=-1)                       # (F, N)

        decay = torch.exp(-tau)
        coef = w_sel * decay * I_inc                                # (F, N)

        active = coef.max(dim=0).values > w_cut
        if not active.any():
            return torch.zeros_like(x)

        idx_act = active.nonzero(as_tuple=True)[0]
        t_a = t_cand[:, active]                                     # (F, n)
        coef_a = coef[:, active]
        t_proj = torch.where(t_a < 0.5 * NEG_BIG, t_a, torch.zeros_like(t_a))

        xa_a = x[active]; ya_a = y[active]
        mxa_a = mu_x[active]; mya_a = mu_y[active]

        # 特征投影点 x_b^f = x - t_f Ω（无效面 t_proj=0，coef=0 不影响结果）
        # clamp 保护：非首选面（w_sel≈0）的投影可能切向出界，防止 searchsorted 越界；
        # 首选面由凸性保证在域内，clamp 对其是恒等操作
        Xb = (xa_a.unsqueeze(0) - t_proj * mxa_a.unsqueeze(0)).clamp(0.0, self.x_end)
        Yb = (ya_a.unsqueeze(0) - t_proj * mya_a.unsqueeze(0)).clamp(0.0, self.y_end)

        # 所有面投影合并成一次插值调用（面主序 reshape 与 repeat 对齐）
        psi_b = self._forward_node_interp(
            Xb.reshape(-1), Yb.reshape(-1),
            mxa_a.repeat(nF), mya_a.repeat(nF)
        ).view(nF, -1)                                              # (F, n)

        g_act = -(coef_a * psi_b).sum(dim=0)                        # (n,)

        g = torch.zeros_like(x)
        return g.scatter(0, idx_act, g_act)

    def _compute_vacuum_g_ie(self, x, y, mu_x, mu_y):
        """Compute vacuum boundary correction g using Inclusion-Exclusion principle."""
        eps = 0.001  # Increased from 0.001 to prevent gradient vanishing/explosion
        g = torch.zeros_like(x)

        # 1. Compute Hermite spatial weights
        eta_left   = self._hermite_weight(x, 'left')   if self.bc_left   == 'V' else torch.zeros_like(x)
        eta_right  = self._hermite_weight(x, 'right')  if self.bc_right  == 'V' else torch.zeros_like(x)
        eta_bottom = self._hermite_weight(y, 'bottom') if self.bc_bottom == 'V' else torch.zeros_like(x)
        eta_top    = self._hermite_weight(y, 'top')    if self.bc_top    == 'V' else torch.zeros_like(x)

        # 2. Extract active points
        active_mask = (eta_left > 0.01) | (eta_right > 0.01) | (eta_bottom > 0.01) | (eta_top > 0.01)
        if not active_mask.any():
            return g

        x_act  = x[active_mask]
        y_act  = y[active_mask]
        mx_act = mu_x[active_mask]
        my_act = mu_y[active_mask]

        # 3. Compute smooth incident indicators
        inc_left   = torch.sigmoid(mx_act / eps)
        inc_right  = torch.sigmoid(-mx_act / eps)
        inc_bottom = torch.sigmoid(my_act / eps)
        inc_top    = torch.sigmoid(-my_act / eps)

        # 4. Build per-boundary info
        x_bounds = []
        y_bounds = []

        if self.bc_left == 'V':
            w = eta_left[active_mask] * inc_left
            x_b = torch.zeros_like(x_act)
            psi_b = self._forward_node_interp(x_b, y_act, mx_act, my_act)
            x_bounds.append(('left', w, psi_b, x_b))
        if self.bc_right == 'V':
            w = eta_right[active_mask] * inc_right
            x_b = torch.full_like(x_act, self.x_end)
            psi_b = self._forward_node_interp(x_b, y_act, mx_act, my_act)
            x_bounds.append(('right', w, psi_b, x_b))
        if self.bc_bottom == 'V':
            w = eta_bottom[active_mask] * inc_bottom
            y_b = torch.zeros_like(x_act)
            psi_b = self._forward_node_interp(x_act, y_b, mx_act, my_act)
            y_bounds.append(('bottom', w, psi_b, y_b))
        if self.bc_top == 'V':
            w = eta_top[active_mask] * inc_top
            y_b = torch.full_like(x_act, self.y_end)
            psi_b = self._forward_node_interp(x_act, y_b, mx_act, my_act)
            y_bounds.append(('top', w, psi_b, y_b))

        # 5. Inclusion-Exclusion Aggregation
        # First-order terms
        g_act = torch.zeros_like(x_act)
        for _, w, psi_b, _ in x_bounds + y_bounds:
            g_act = g_act - w * psi_b

        # Second-order terms (only x-y pairs can form corners)
        for _, wx, _, x_coord in x_bounds:
            for _, wy, _, y_coord in y_bounds:
                corner_mask = (wx > 0.01) & (wy > 0.01)
                if not corner_mask.any():
                    continue

                psi_corner = self._forward_node_interp(
                    x_coord[corner_mask], y_coord[corner_mask],
                    mx_act[corner_mask], my_act[corner_mask]
                )

                correction = torch.zeros_like(x_act)
                idx = corner_mask.nonzero(as_tuple=True)[0]
                correction = correction.scatter(0, idx,
                    wx[corner_mask] * wy[corner_mask] * psi_corner)
                g_act = g_act + correction

        # 6. Write back using scatter (autograd-safe)
        idx_act = active_mask.nonzero(as_tuple=True)[0]
        g = g.scatter(0, idx_act, g_act)
        return g

    def _apply_bc_hard(self, psi_free, x, y, mu_x, mu_y):
        """Apply vacuum + reflective BC with on-demand reflection evaluation."""
        # 1. Apply Vacuum BC
        g = self._compute_vacuum_g(x, y, mu_x, mu_y)
        psi_out = psi_free + g

        # 2. Apply Reflective BC blending
        alpha_x = torch.zeros_like(x)
        alpha_y = torch.zeros_like(y)

        if self.bc_left == 'R':
            alpha_x = torch.where(x < self.delta,
                                  torch.max(alpha_x, self._hermite_weight(x, 'left')), alpha_x)
        if self.bc_right == 'R':
            alpha_x = torch.where(x > self.x_end - self.delta,
                                  torch.max(alpha_x, self._hermite_weight(x, 'right')), alpha_x)
        if self.bc_bottom == 'R':
            alpha_y = torch.where(y < self.delta,
                                  torch.max(alpha_y, self._hermite_weight(y, 'bottom')), alpha_y)
        if self.bc_top == 'R':
            alpha_y = torch.where(y > self.y_end - self.delta,
                                  torch.max(alpha_y, self._hermite_weight(y, 'top')), alpha_y)

        mask_ref = (alpha_x > 0) | (alpha_y > 0)
        if mask_ref.any():
            x_r = x[mask_ref]
            y_r = y[mask_ref]
            mx_r = mu_x[mask_ref]
            my_r = mu_y[mask_ref]
            ax = alpha_x[mask_ref]
            ay = alpha_y[mask_ref]

            psi_orig = psi_out[mask_ref].clone()

            # Bilinear blending weights
            w00 = (1 - ax) * (1 - ay)
            w10 = ax * (1 - ay)
            w01 = (1 - ax) * ay
            w11 = ax * ay

            # Initialize blend with original flux
            psi_blend = w00 * psi_orig

            # --- ON-DEMAND REFLECTION EVALUATION ---
            # Only evaluate x-reflection if w10 is non-zero
            mask_xr = w10 > 1e-6
            if mask_xr.any():
                x_m = x_r[mask_xr]
                y_m = y_r[mask_xr]
                mx_m = torch.abs(mx_r[mask_xr])
                my_m = my_r[mask_xr]
                psi_xr_free = self._forward_node_interp(x_m, y_m, mx_m, my_m)
                g_xr = self._compute_vacuum_g(x_m, y_m, mx_m, my_m)
                psi_xr = psi_xr_free + g_xr
                
                idx_xr = mask_xr.nonzero(as_tuple=True)[0]
                psi_blend = psi_blend.scatter(0, idx_xr, psi_blend[mask_xr] + w10[mask_xr] * psi_xr)

            # Only evaluate y-reflection if w01 is non-zero
            mask_yr = w01 > 1e-6
            if mask_yr.any():
                x_m = x_r[mask_yr]
                y_m = y_r[mask_yr]
                mx_m = mx_r[mask_yr]
                my_m = torch.abs(my_r[mask_yr])
                psi_yr_free = self._forward_node_interp(x_m, y_m, mx_m, my_m)
                g_yr = self._compute_vacuum_g(x_m, y_m, mx_m, my_m)
                psi_yr = psi_yr_free + g_yr
                
                idx_yr = mask_yr.nonzero(as_tuple=True)[0]
                psi_blend = psi_blend.scatter(0, idx_yr, psi_blend[mask_yr] + w01[mask_yr] * psi_yr)

            # Only evaluate xy-reflection if w11 is non-zero
            mask_xyr = w11 > 1e-6
            if mask_xyr.any():
                x_m = x_r[mask_xyr]
                y_m = y_r[mask_xyr]
                mx_m = torch.abs(mx_r[mask_xyr])
                my_m = torch.abs(my_r[mask_xyr])
                psi_xyr_free = self._forward_node_interp(x_m, y_m, mx_m, my_m)
                g_xyr = self._compute_vacuum_g(x_m, y_m, mx_m, my_m)
                psi_xyr = psi_xyr_free + g_xyr
                
                idx_xyr = mask_xyr.nonzero(as_tuple=True)[0]
                psi_blend = psi_blend.scatter(0, idx_xyr, psi_blend[mask_xyr] + w11[mask_xyr] * psi_xyr)

            # Scatter blend back to full tensor
            idx_ref = mask_ref.nonzero(as_tuple=True)[0]
            psi_out = psi_out.scatter(0, idx_ref, psi_blend)

        return psi_out

    def forward(self, x, y, mu_x, mu_y, keff=None, phi_old_interp=None):
        psi_free = self._forward_node_interp(x, y, mu_x, mu_y)
        psi = self._apply_bc_hard(psi_free, x, y, mu_x, mu_y)
        return psi
