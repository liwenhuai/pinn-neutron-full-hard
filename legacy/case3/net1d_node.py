# net1d_node.py
# 1D 节点网络线性插值硬约束 v2.3
# 核心改动：借鉴2D版本的设计模式，使用searchsorted和批量前向
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp
import numpy as np

class FourierEmbedding(nn.Module):
    def __init__(self, in_dim=2, fourier_dim=64, sigma=1.0):
        super().__init__()
        self.register_buffer('B', torch.randn(in_dim, fourier_dim // 2) * sigma)

    def forward(self, x):
        if x.dim() == 1:
            x = x.unsqueeze(-1)
        x_proj = 2 * np.pi * (x @ self.B)
        return torch.cat([torch.sin(x_proj), torch.cos(x_proj)], dim=-1)

class SingleNodeNet(nn.Module):
    """单个节点完全独立的网络"""
    def __init__(self, fourier_dim=64, n_hidden=256, n_layers=5, sigma=1.0, use_checkpoint=False):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.embed = FourierEmbedding(2, fourier_dim, sigma=sigma)
        layers = []
        d = fourier_dim
        for _ in range(n_layers):
            layers.extend([nn.Linear(d, n_hidden), nn.Tanh()])
            d = n_hidden
        self.backbone = nn.Sequential(*layers)
        self.head = nn.Linear(n_hidden, 1)

    def _forward_impl(self, x, mu):
        inp = torch.stack([x, mu], dim=-1)
        feat = self.embed(inp)
        hidden = self.backbone(feat)
        raw = self.head(hidden).squeeze(-1)
        return F.softplus(raw)

    def forward(self, x, mu):
        if self.use_checkpoint and self.training:
            return cp.checkpoint(self._forward_impl, x, mu, use_reentrant=False)
        return self._forward_impl(x, mu)

class SoftInterfaceNet1D(nn.Module):
    """软约束版本：每个区域采用完全独立的网络（采用2D模式设计）"""
    def __init__(self, x_end, interfaces, n_regions, fourier_dim=64, n_hidden=256, n_layers=5, sigma=1.0, use_checkpoint=False):
        super().__init__()
        self.x_end = float(x_end)
        self.interfaces = sorted([float(v) for v in interfaces])
        self.n_regions = n_regions
        # 每个区域独立网络
        self.region_nets = nn.ModuleList([
            SingleNodeNet(
                fourier_dim=fourier_dim,
                n_hidden=n_hidden,
                n_layers=n_layers,
                sigma=sigma,
                use_checkpoint=use_checkpoint
            ) for _ in range(n_regions)
        ])

    @property
    def shared_net(self):
        """兼容接口：返回自身"""
        return self

    def _region_idx(self, x):
        """★ 采用2D模式：使用searchsorted计算区域索引（非梯度）"""
        if len(self.interfaces) > 0:
            bx = torch.tensor(self.interfaces, device=x.device, dtype=x.dtype)
            idx = torch.searchsorted(bx, x, side='left')
        else:
            idx = torch.zeros_like(x, dtype=torch.long)
        return idx

    def forward(self, x, mu, head_idx=None):
        if head_idx is not None:
            return self.region_nets[head_idx](x, mu)
        rid = self._region_idx(x)
        # 批量计算所有区域
        all_out = []
        for i, net in enumerate(self.region_nets):
            all_out.append(net(x, mu))
        all_out = torch.stack(all_out, dim=1)
        # 使用gather选择对应区域（与2D相同的方式）
        return all_out.gather(1, rid.unsqueeze(1)).squeeze(1)

class HardInterfaceNet1D(nn.Module):
    def __init__(self, x_end, interfaces, bc_left, bc_right, sigma_t, sigma_s, nu_sigma_f, mu_phi, w_phi, bc_mode='all_hard_buffer', delta=0.05, fourier_dim=64, n_hidden=256, n_layers=5, sigma=1.0, use_checkpoint=False):
        super().__init__()
        self.x_end = float(x_end)
        self.interfaces = sorted([float(v) for v in interfaces])
        self.n_regions = len(self.interfaces) + 1
        self.n_nodes = self.n_regions + 1
        self.bc_mode = bc_mode
        self.bc_left = bc_left
        self.bc_right = bc_right
        self.delta = float(delta)

        self.register_buffer('sigma_t', torch.tensor(sigma_t, dtype=torch.float32))
        self.register_buffer('sigma_s', torch.tensor(sigma_s, dtype=torch.float32))
        self.register_buffer('nu_sigma_f', torch.tensor(nu_sigma_f, dtype=torch.float32))
        if isinstance(mu_phi, np.ndarray):
            self.register_buffer('mu_phi', torch.from_numpy(mu_phi).float())
            self.register_buffer('w_phi', torch.from_numpy(w_phi).float())
        else:
            self.register_buffer('mu_phi', mu_phi.clone().detach().float())
            self.register_buffer('w_phi', w_phi.clone().detach().float())

        nodes = [0.0] + self.interfaces + [self.x_end]
        self.register_buffer('nodes_tensor', torch.tensor(nodes, dtype=torch.float32))

        # 每个节点独立网络
        self.node_nets = nn.ModuleList([
            SingleNodeNet(fourier_dim=fourier_dim, n_hidden=n_hidden, n_layers=n_layers, sigma=sigma, use_checkpoint=use_checkpoint) 
            for _ in range(self.n_nodes)
        ])

    @property
    def shared_net(self):
        return self

    def _region_idx(self, x):
        """★ 采用2D模式：使用searchsorted计算区域索引（非梯度）"""
        if len(self.interfaces) > 0:
            bx = torch.tensor(self.interfaces, device=x.device, dtype=x.dtype)
            idx = torch.searchsorted(bx, x, side='left')
        else:
            idx = torch.zeros_like(x, dtype=torch.long)
        return idx

    def _unit_idx(self, x):
        """计算节点索引（用于插值）"""
        return self._region_idx(x)

    def _forward_node_interp(self, x, mu):
        """裸网络输出（每个节点独立计算后线性插值）"""
        unit_idx = self._unit_idx(x)
        x_left = self.nodes_tensor[unit_idx]
        x_right = self.nodes_tensor[unit_idx + 1]
        dx = x_right - x_left + 1e-12
        w_left = (x_right - x) / dx
        w_right = (x - x_left) / dx

        # 逐个节点前向
        node_vals = []
        for i in range(self.n_nodes):
            node_vals.append(self.node_nets[i](x, mu))
        all_out = torch.stack(node_vals, dim=1)
        node_left = torch.gather(all_out, 1, unit_idx.unsqueeze(1)).squeeze(1)
        node_right = torch.gather(all_out, 1, (unit_idx + 1).unsqueeze(1)).squeeze(1)
        psi = w_left * node_left + w_right * node_right
        return psi

    def _hermite_weight(self, x, face):
        if face == 'left':
            tau = torch.clamp(x / self.delta, 0.0, 1.0)
        else:
            tau = torch.clamp((self.x_end - x) / self.delta, 0.0, 1.0)
        return (1.0 - tau) ** 2 * (1.0 + 2.0 * tau)

    def _compute_vacuum_g(self, x, mu):
        g = torch.zeros_like(x)
        eps = 0.001
        if self.bc_left == 'V':
            eta = self._hermite_weight(x, 'left')
            eta = eta ** 2 * (3.0 - 2.0 * eta)
            x_b = torch.zeros_like(x)
            psi_b = self._forward_node_interp(x_b, mu)
            inc = torch.sigmoid(mu / eps)
            g = g - psi_b * eta * inc
        if self.bc_right == 'V':
            eta = self._hermite_weight(x, 'right')
            eta = eta ** 2 * (3.0 - 2.0 * eta)
            x_b = torch.full_like(x, self.x_end)
            psi_b = self._forward_node_interp(x_b, mu)
            inc = torch.sigmoid(-mu / eps)
            g = g - psi_b * eta * inc
        return g

    def _apply_bc_hard(self, psi_free, x, mu):
        g = self._compute_vacuum_g(x, mu)
        psi_out = psi_free + g

        alpha = torch.zeros_like(x)
        if self.bc_left == 'R':
            alpha = self._hermite_weight(x, 'left')
        if self.bc_right == 'R':
            alpha = torch.where(x > self.x_end - self.delta, torch.max(alpha, self._hermite_weight(x, 'right')), alpha)

        mask_ref = alpha > 0
        if mask_ref.any():
            psi_00 = psi_out[mask_ref].clone()
            psi_sym_free = self._forward_node_interp(x[mask_ref], torch.abs(mu[mask_ref]))
            g_sym = self._compute_vacuum_g(x[mask_ref], torch.abs(mu[mask_ref]))
            psi_sym = psi_sym_free + g_sym
            a = alpha[mask_ref]
            psi_ref = a * psi_sym + (1.0 - a) * psi_00
            psi_out = psi_out.clone()
            psi_out[mask_ref] = psi_ref
        return psi_out

    def forward(self, x, mu, keff=None, phi_old_interp=None):
        psi_free = self._forward_node_interp(x, mu)
        psi = self._apply_bc_hard(psi_free, x, mu)
        return psi
