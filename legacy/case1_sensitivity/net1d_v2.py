# net1d_v2.py
"""
一维中子输运 PINN — 共享单网络 + 反射插值硬约束 + 真空双模式硬约束

修改(v2):
- Buffer内部 (mu>0)/(mu<<0) 判断改用光滑 sigmoid，保证训练梯度连续。
- 其余逻辑与 v1 保持一致。
"""

import torch
import torch.nn as nn


class FourierEmbedding(nn.Module):
    def __init__(self, in_dim, fourier_dim=64):
        super().__init__()
        self.linear = nn.Linear(in_dim, fourier_dim // 2, bias=False)
        nn.init.xavier_normal_(self.linear.weight)

    def forward(self, x):
        x_proj = self.linear(x)
        return torch.cat([torch.sin(x_proj), torch.cos(x_proj)], dim=-1)


class PsiNet1D(nn.Module):
    def __init__(self, bc_x0, bc_x1, delta=0.02, fourier_dim=64,
                 vacuum_mode='mask',
                 use_reflective_hard=True,n_hidden = 256):
        super().__init__()
        self.delta = delta
        self.vacuum_mode = vacuum_mode
        self.use_reflective_hard = use_reflective_hard
        self.n_hidden = n_hidden


        self.reflect_x0 = (bc_x0 == 'R')
        self.reflect_x1 = (bc_x1 == 'R')
        self.vacuum_x0 = (bc_x0 == 'V')
        self.vacuum_x1 = (bc_x1 == 'V')

        self.embed = FourierEmbedding(2, fourier_dim)
        self.mlp = self._build_mlp(fourier_dim)

    def _build_mlp(self, fourier_dim):
        layers = []
        hidden, in_dim = self.n_hidden, fourier_dim
        for _ in range(5):
            layers.extend([nn.Linear(in_dim, hidden), nn.Tanh()])
            in_dim = hidden
        layers.append(nn.Linear(hidden, 1))
        return nn.Sequential(*layers)

    def _N(self, x, mu):
        """共享基础网络 N(x, μ)"""
        inp = torch.stack([x, mu], dim=-1)
        raw = self.mlp(self.embed(inp)).squeeze(-1)
        return torch.nn.functional.softplus(raw)

    def _hermite_weight(self, x, face):
        """
        三次 Hermite 距离权重函数，边界处为1，delta处为0，且一阶导数为0。
        """
        if face == 'x0':
            tau = torch.clamp(x / self.delta, 0.0, 1.0)
        else:  # x1
            tau = torch.clamp((1.0 - x) / self.delta, 0.0, 1.0)
        return (1.0 - tau) ** 2 * (1.0 + 2.0 * tau)

    def _reflective_factor(self, x):
        """反射插值权重 α(x)"""
        if not self.use_reflective_hard:
            return None

        if self.reflect_x0 and self.reflect_x1:
            return None

        alpha = torch.zeros_like(x)
        if self.reflect_x0:
            alpha = self._hermite_weight(x, 'x0')
        elif self.reflect_x1:
            alpha = self._hermite_weight(x, 'x1')
        return alpha

    def forward_free(self, x, mu):
        """
        反射硬约束后的“自由”解 F(x,μ)，不含真空修正。
        """
        mu_abs = torch.abs(mu)
        if self.reflect_x0 and self.reflect_x1:
            return self._N(x, mu_abs)

        alpha = self._reflective_factor(x)
        if alpha is not None:
            return alpha * self._N(x, mu_abs) + (1.0 - alpha) * self._N(x, mu)
        return self._N(x, mu)

    def forward(self, x, mu, apply_vacuum=True):
        psi = self.forward_free(x, mu)
        if not apply_vacuum:
            return psi

        if self.vacuum_mode == 'mask':
            psi = psi * self._vacuum_mask(x, mu)
        elif self.vacuum_mode == 'buffer':
            psi = self._vacuum_buffer(x, mu, psi)
        return psi

    # ── 真空 Mask（乘性） ──
    def _vacuum_mask(self, x, mu):
        M = torch.ones_like(x)
        eps = 0.001
        if self.vacuum_x0:
            b = self._hermite_weight(x, 'x0')
            M = M * (1.0 - b * torch.sigmoid(mu / eps))
        if self.vacuum_x1:
            b = self._hermite_weight(x, 'x1')
            M = M * (1.0 - b * torch.sigmoid(-mu / eps))
        return torch.clamp(M, 0, 1)

    # ── 真空 Buffer（加性，推荐） ──
    def _vacuum_buffer(self, x, mu, psi_free):
        g = torch.zeros_like(x)
        eps = 0.001  # 光滑过渡宽度，用于进入方向判断

        if self.vacuum_x0:
            tau = (self.delta - x) / self.delta
            tau = torch.clamp(tau, 0.0, 1.0)
            eta = tau ** 2 * (3.0 - 2.0 * tau)  # Hermite基，支集 [0, δ]

            x_b = torch.full_like(x, 0.0)
            psi_b = self.forward_free(x_b, mu)
            inc = torch.sigmoid(mu / eps)  # mu>0 时 ≈1
            g = g - psi_b * eta * inc

        if self.vacuum_x1:
            tau = (x - (1.0 - self.delta)) / self.delta
            tau = torch.clamp(tau, 0.0, 1.0)
            eta = tau ** 2 * (3.0 - 2.0 * tau)  # 支集 [1-δ, 1]

            x_b = torch.full_like(x, 1.0)
            psi_b = self.forward_free(x_b, mu)
            inc = torch.sigmoid(-mu / eps)  # mu<<0 时 ≈1
            g = g - psi_b * eta * inc

        return psi_free + g
