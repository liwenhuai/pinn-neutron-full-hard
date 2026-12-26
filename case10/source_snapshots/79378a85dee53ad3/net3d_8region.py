# net3d_8region_char.py
# 3D Node Network Trilinear Interpolation Hard Constraint
# 【2026-07 v3：新增特征投影真空约束 vacuum_mode='char'，IE 保留作对照】
# 【2026-07 v2：cell-batched bmm + 边界评估合并调用】
#
# 与 v1 的数学等价性说明：
#   1. 27 个节点网络保持完全独立的参数（nn.ModuleList 不变，
#      state_dict 键名与 v1 一致，旧 checkpoint 可直接加载续训）。
#   2. 前向时按 cell 把该 cell 的 8 个角点网络权重 torch.stack 成
#      (8, out, in)，输入 (8, n_c, d) 经 bmm/baddbmm 一次算完——
#      与逐网独立 forward 是同一组矩阵乘，仅 kernel 组织方式不同。
#      stack 是图内操作，backward 把各 cell 的梯度自动路由回
#      27 个独立参数；共享节点（被多个 cell 邻接）的梯度 = 各 cell
#      贡献之和，与 v1 逐网累加严格一致。
#   3. 零填充：batch 维 = cell 的 8 个角点网，行数 = 该 cell 真实
#      行数，FLOPs 与 v1 完全相等（每行本就过 8 个网）。
#   4. 真空/反射边界评估合并：v1 对 3 个真空面分别调插值前向、
#      反射 7 组镜像方向各调一次（其内部嵌套 vacuum_g）；v2 把
#      所有待评估点集 cat 成一次插值调用，再 index_add_ 拆分累加。
#      评估点、权重、数学表达式与 v1 逐项相同。
#
# 性能动机（v1 瓶颈）：
#   v1 每次 _forward_node_interp：8 cell × 8 网 × ~14 kernel ≈ 900
#   个小 kernel 串行发射 + argsort/bincount 同步；单 chunk 调用
#   ~11 次（主前向 1 + 真空 3 + 反射 7）≈ 10^4 小 kernel，GPU 处于
#   launch-bound（利用率 30-50%）。v2 单 chunk 插值调用 ≤4 次，
#   每次为 8 cell × 每层 1 个大 bmm，kernel 总量降约一个量级且
#   单个 kernel 足以填满 SM。
#
# 结构保持：
#   1. Soft: 8 independent region networks (evaluate-all + gather by region id) — 未改动
#   2. Hard: 27 (3x3x3) independent node networks + trilinear interpolation
#   3. Vacuum BC: Inclusion-Exclusion principle
#      (6 faces, sign - ; 12 edges, sign + ; 8 corners, sign -)
#   4. Reflective BC: Hermite blending, 7 mirrored directions (abs per axis)
#   5. Autograd-safe scatter / index_add 操作
#   6. Smooth angle indicators (eps=0.001)

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp
import numpy as np


def local_quadratics(q):
    return torch.cat((q.square(),(q[...,0]*q[...,1]).unsqueeze(-1),
                      (q[...,1]*q[...,2]).unsqueeze(-1),(q[...,0]*q[...,2]).unsqueeze(-1)),dim=-1)


class FourierEmbedding3D(nn.Module):
    def __init__(self, in_dim=6, fourier_dim=64, sigma=1.0):
        super().__init__()
        self.register_buffer('B', torch.randn(in_dim, fourier_dim // 2) * sigma)

    def forward(self, x):
        if x.dim() == 1:
            x = x.unsqueeze(-1)
        x_proj = 2 * np.pi * (x @ self.B)
        return torch.cat([torch.sin(x_proj), torch.cos(x_proj)], dim=-1)


class SingleRegionNet3D(nn.Module):
    """Independent network for each region (soft constraint)."""
    def __init__(self, fourier_dim=64, n_hidden=256, n_layers=5, sigma=1.0,
                 use_checkpoint=False, domain=None):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.embed = FourierEmbedding3D(6, fourier_dim, sigma=sigma)
        # 坐标归一化尺度: [1/Lx, 1/Ly, 1/Lz, 1, 1, 1]; None = 不归一化
        if domain is None:
            cs = torch.ones(6)
        else:
            cs = torch.tensor([1.0 / domain[0], 1.0 / domain[1], 1.0 / domain[2],
                               1.0, 1.0, 1.0], dtype=torch.float32)
        self.register_buffer('coord_in_scale', cs)
        layers = []
        d = fourier_dim + 6                     # +6: 拼接归一化原始坐标跳连
        for _ in range(n_layers):
            layers.extend([nn.Linear(d, n_hidden), nn.Tanh()])
            d = n_hidden
        self.backbone = nn.Sequential(*layers)
        self.head = nn.Linear(n_hidden, 1)
        with torch.no_grad():
            self.head.weight.mul_(0.1)                      # 初始输出方差缩小 10 倍
            # softplus(raw) ≈ φ0 ⇒ raw0 = ln(exp(φ0)-1)，φ0 取 0.5 量级
            self.head.bias.fill_(float(np.log(np.expm1(0.5))))

    def _forward_impl(self, x, y, z, mu_x, mu_y, mu_z):
        inp = torch.stack([x, y, z, mu_x, mu_y, mu_z], dim=-1)
        inp_n = inp * self.coord_in_scale
        feat = torch.cat([self.embed(inp_n), inp_n], dim=-1)
        hidden = self.backbone(feat)
        raw = self.head(hidden).squeeze(-1)
        return F.softplus(raw)

    def forward(self, x, y, z, mu_x, mu_y, mu_z):
        if self.use_checkpoint and self.training:
            return cp.checkpoint(self._forward_impl, x, y, z, mu_x, mu_y, mu_z, use_reentrant=False)
        return self._forward_impl(x, y, z, mu_x, mu_y, mu_z)


class SingleNodeNet3D(nn.Module):
    """Independent network for each node (hard constraint).

    v2 中本类仅作为参数容器（保持 state_dict 键名与 v1 一致）；
    Hard 前向由 HardInterfaceNet3D._forward_cell_batched 以 bmm 批量执行。
    """
    def __init__(self, fourier_dim=64, n_hidden=256, n_layers=5, sigma=1.0,
                 use_checkpoint=False, domain=None, local_polynomial=False):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.embed = FourierEmbedding3D(6, fourier_dim, sigma=sigma)
        # 坐标归一化尺度: [1/Lx, 1/Ly, 1/Lz, 1, 1, 1]; None = 不归一化
        if domain is None:
            cs = torch.ones(6)
        else:
            cs = torch.tensor([1.0 / domain[0], 1.0 / domain[1], 1.0 / domain[2],
                               1.0, 1.0, 1.0], dtype=torch.float32)
        self.register_buffer('coord_in_scale', cs)
        self.local_polynomial=bool(local_polynomial)
        if self.local_polynomial:
            self.poly_weight=nn.Parameter(torch.zeros(n_hidden,6))
            self.register_buffer('poly_center',torch.zeros(3),persistent=False)
            self.register_buffer('poly_scale',torch.ones(3),persistent=False)
        layers = []
        d = fourier_dim + 6                     # +6: 拼接归一化原始坐标跳连
        for _ in range(n_layers):
            layers.extend([nn.Linear(d, n_hidden), nn.Tanh()])
            d = n_hidden
        self.backbone = nn.Sequential(*layers)
        self.head = nn.Linear(n_hidden, 1)

        with torch.no_grad():
            self.head.weight.mul_(0.1)                      # 初始输出方差缩小 10 倍
            # softplus(raw) ≈ φ0 ⇒ raw0 = ln(exp(φ0)-1)，φ0 取 0.5 量级
            self.head.bias.fill_(float(np.log(np.expm1(0.5))))


    def _forward_impl(self, x, y, z, mu_x, mu_y, mu_z):
        inp = torch.stack([x, y, z, mu_x, mu_y, mu_z], dim=-1)
        inp_n = inp * self.coord_in_scale
        feat = torch.cat([self.embed(inp_n), inp_n], dim=-1)
        if self.local_polynomial:
            poly=local_quadratics((inp_n[...,:3]-self.poly_center)*self.poly_scale)
            hidden=self.backbone[0](feat)+F.linear(poly,self.poly_weight)
            for layer in self.backbone[1:]:hidden=layer(hidden)
        else:
            hidden = self.backbone(feat)
        raw = self.head(hidden).squeeze(-1)
        return F.softplus(raw) 

    def forward(self, x, y, z, mu_x, mu_y, mu_z):
        if self.use_checkpoint and self.training:
            return cp.checkpoint(self._forward_impl, x, y, z, mu_x, mu_y, mu_z, use_reentrant=False)
        return self._forward_impl(x, y, z, mu_x, mu_y, mu_z)


class SoftInterfaceNet3D(nn.Module):
    """Soft constraint version: Independent network per region (8 regions for 2x2x2)."""
    def __init__(self, x_end, y_end, z_end, interfaces_x, interfaces_y, interfaces_z,
                 fourier_dim=64, n_hidden=256, n_layers=5, sigma=1.0, use_checkpoint=False):
        super().__init__()
        self.x_end = float(x_end)
        self.y_end = float(y_end)
        self.z_end = float(z_end)
        self.interfaces_x = sorted([float(v) for v in interfaces_x]) if interfaces_x else []
        self.interfaces_y = sorted([float(v) for v in interfaces_y]) if interfaces_y else []
        self.interfaces_z = sorted([float(v) for v in interfaces_z]) if interfaces_z else []
        self.n_regions_x = len(self.interfaces_x) + 1
        self.n_regions_y = len(self.interfaces_y) + 1
        self.n_regions_z = len(self.interfaces_z) + 1
        self.n_regions = self.n_regions_x * self.n_regions_y * self.n_regions_z

        self.register_buffer('interfaces_x_tensor', torch.tensor(self.interfaces_x, dtype=torch.float32))
        self.register_buffer('interfaces_y_tensor', torch.tensor(self.interfaces_y, dtype=torch.float32))
        self.register_buffer('interfaces_z_tensor', torch.tensor(self.interfaces_z, dtype=torch.float32))

        self.region_nets = nn.ModuleList([
            SingleRegionNet3D(
                fourier_dim=fourier_dim, n_hidden=n_hidden, n_layers=n_layers,
                sigma=sigma, use_checkpoint=use_checkpoint,
                domain=(self.x_end, self.y_end, self.z_end)
            ) for _ in range(self.n_regions)
        ])

    @property
    def shared_net(self):
        return self

    def _region_idx(self, x, y, z):
        if len(self.interfaces_x) > 0:
            idx_x = torch.searchsorted(self.interfaces_x_tensor, x, side='left')
        else:
            idx_x = torch.zeros_like(x, dtype=torch.long)
        if len(self.interfaces_y) > 0:
            idx_y = torch.searchsorted(self.interfaces_y_tensor, y, side='left')
        else:
            idx_y = torch.zeros_like(y, dtype=torch.long)
        if len(self.interfaces_z) > 0:
            idx_z = torch.searchsorted(self.interfaces_z_tensor, z, side='left')
        else:
            idx_z = torch.zeros_like(z, dtype=torch.long)
        return idx_x * (self.n_regions_y * self.n_regions_z) + idx_y * self.n_regions_z + idx_z

    def forward(self, x, y, z, mu_x, mu_y, mu_z, keff=None, phi_old_interp=None):
        rid = self._region_idx(x, y, z)
        all_out = []
        for net in self.region_nets:
            all_out.append(net(x, y, z, mu_x, mu_y, mu_z))
        all_out = torch.stack(all_out, dim=1)
        return all_out.gather(1, rid.unsqueeze(1)).squeeze(1)


class HardInterfaceNet3D(nn.Module):
    """Hard constraint version using Node Networks and Trilinear Interpolation.

    v2: per-cell batched bmm (8 corner nets stacked, zero padding) +
    merged boundary evaluation (vacuum faces/edges/corners in ONE interp call;
    7 reflection combos in ONE interp + ONE vacuum_g call).

    Vacuum BC correction uses Inclusion-Exclusion principle:
        g = -Sum(faces) + Sum(edges) - Sum(corners)
    Reflective BC blending uses Hermite weights (unchanged math).
    """
    def __init__(self, x_end, y_end, z_end, interfaces_x, interfaces_y, interfaces_z,
                 bc_left, bc_right, bc_bottom, bc_top, bc_front, bc_back,
                 sigma_t, sigma_s, nu_sigma_f, bc_mode='all_hard_buffer', delta=0.05,
                 fourier_dim=64, n_hidden=256, n_layers=5, sigma=1.0, use_checkpoint=False,
                 vacuum_mode='char', vacuum_char_T=None,
                 eval_mode='gather', gather_sub_chunk=768,
                 node_specs=None, local_polynomial=False):
        # node_specs: 可选, 长度 n_nodes 的 (fourier_dim, n_hidden, n_layers) 元组列表,
        # 实现"按区域分配网络表达力" (如强吸收体邻域节点用大网络)。None = 全体同构。
        super().__init__()
        self.x_end = float(x_end)
        self.y_end = float(y_end)
        self.z_end = float(z_end)
        self.interfaces_x = sorted([float(v) for v in interfaces_x]) if interfaces_x else []
        self.interfaces_y = sorted([float(v) for v in interfaces_y]) if interfaces_y else []
        self.interfaces_z = sorted([float(v) for v in interfaces_z]) if interfaces_z else []

        self.bc_mode = bc_mode
        self.bc_left = bc_left
        self.bc_right = bc_right
        self.bc_bottom = bc_bottom
        self.bc_top = bc_top
        self.bc_front = bc_front
        self.bc_back = bc_back
        self.delta = float(delta)
        self.use_checkpoint = bool(use_checkpoint)
        self.local_polynomial=bool(local_polynomial)

        # 【v3】真空约束模式：'ie' = Inclusion-Exclusion 正交投影（v2 原方案）；
        #       'char' = 特征投影 + 解析指数衰减（沿 -Ω 回溯首次碰面，单项修正）
        assert vacuum_mode in ('ie', 'char', 'exact_char', 'product', 'ray', 'none'), f"Unsupported vacuum_mode: {vacuum_mode}"
        if vacuum_mode in ('exact_char', 'product') and any(v!='V' for v in [bc_left,bc_right,bc_bottom,bc_top,bc_front,bc_back]):
            raise ValueError('Exact/product characteristic lifting requires six vacuum faces')
        self.vacuum_mode = vacuum_mode
        # softmax 光滑最小温度：默认取最小域尺度的 1e-3（远小于任何特征距离，
        # 等值分支混合仍精确，仅消除切换面 C1 折痕）
        if vacuum_char_T is None:
            vacuum_char_T = 1e-3 * min(self.x_end, self.y_end, self.z_end)
        self.vacuum_char_T = float(vacuum_char_T)

        self.register_buffer('sigma_t', torch.tensor(sigma_t, dtype=torch.float32))
        self.register_buffer('sigma_s', torch.tensor(sigma_s, dtype=torch.float32))
        self.register_buffer('nu_sigma_f', torch.tensor(nu_sigma_f, dtype=torch.float32))
        self.register_buffer('interfaces_x_tensor', torch.tensor(self.interfaces_x, dtype=torch.float32))
        self.register_buffer('interfaces_y_tensor', torch.tensor(self.interfaces_y, dtype=torch.float32))
        self.register_buffer('interfaces_z_tensor', torch.tensor(self.interfaces_z, dtype=torch.float32))

        nodes_x = [0.0] + self.interfaces_x + [self.x_end]
        nodes_y = [0.0] + self.interfaces_y + [self.y_end]
        nodes_z = [0.0] + self.interfaces_z + [self.z_end]
        self.n_nodes_x = len(nodes_x)
        self.n_nodes_y = len(nodes_y)
        self.n_nodes_z = len(nodes_z)
        self.n_nodes = self.n_nodes_x * self.n_nodes_y * self.n_nodes_z

        self.register_buffer('nodes_x_tensor', torch.tensor(nodes_x, dtype=torch.float32))
        self.register_buffer('nodes_y_tensor', torch.tensor(nodes_y, dtype=torch.float32))
        self.register_buffer('nodes_z_tensor', torch.tensor(nodes_z, dtype=torch.float32))

        if node_specs is None:
            node_specs = [(fourier_dim, n_hidden, n_layers)] * self.n_nodes
        assert len(node_specs) == self.n_nodes, \
            f'node_specs 长度 {len(node_specs)} != 节点数 {self.n_nodes}'
        # 记录每个网的结构签名 (供 gather 分组 / grouped 异构回退判断)
        self.node_nets = nn.ModuleList([
            SingleNodeNet3D(
                fourier_dim=fd, n_hidden=nh, n_layers=nl,
                sigma=sigma, use_checkpoint=use_checkpoint,
                domain=(self.x_end, self.y_end, self.z_end),local_polynomial=self.local_polynomial
            ) for (fd, nh, nl) in node_specs
        ])
        for _n, _sp in zip(self.node_nets, node_specs):
            _n._spec = tuple(_sp)
        if self.local_polynomial:
            axes=[self.nodes_x_tensor,self.nodes_y_tensor,self.nodes_z_tensor]
            ends=torch.tensor([self.x_end,self.y_end,self.z_end])
            centres=torch.stack(torch.meshgrid(*axes,indexing='ij'),-1).reshape(-1,3)/ends
            scales=(ends/torch.stack([torch.diff(v).min() for v in axes])).expand(self.n_nodes,-1).clone()
            self.register_buffer('_poly_centres',centres,persistent=False)
            self.register_buffer('_poly_scales',scales,persistent=False)
            for i,net in enumerate(self.node_nets):
                net.poly_center.copy_(centres[i]);net.poly_scale.copy_(scales[i])

        # 【异构分组】按结构签名把节点分成若干组; gather 缓存每组独立堆叠,
        # 前向时按角点所属组路由到对应缓存做 bmm。
        _sig2group = {}
        for _i, _sp in enumerate(node_specs):
            _sig2group.setdefault(tuple(_sp), []).append(_i)
        self._arch_groups = list(_sig2group.values())          # list[list[node_id]]
        _node_group = torch.zeros(self.n_nodes, dtype=torch.long)
        for _gi, _ids in enumerate(self._arch_groups):
            _node_group[torch.as_tensor(_ids, dtype=torch.long)] = _gi
        self.register_buffer('_node_group', _node_group, persistent=False)
        self.n_arch_groups = len(self._arch_groups)

        # 【v2】预计算每个 cell 的 8 个角点节点 id（顺序与三线性权重 k=0..7 对齐）
        n_cells_x = self.n_nodes_x - 1
        n_cells_y = self.n_nodes_y - 1
        n_cells_z = self.n_nodes_z - 1
        n_yz = self.n_nodes_y * self.n_nodes_z
        self._cell_nodes = []
        for cx in range(n_cells_x):
            for cy in range(n_cells_y):
                for cz in range(n_cells_z):
                    # 按 v1 原始顺序显式构造（o[0]=(cx,cy,cz), o[1]=(cx+1,cy,cz), ...）
                    nids = [
                        cx * n_yz + cy * self.n_nodes_z + cz,
                        (cx + 1) * n_yz + cy * self.n_nodes_z + cz,
                        cx * n_yz + (cy + 1) * self.n_nodes_z + cz,
                        (cx + 1) * n_yz + (cy + 1) * self.n_nodes_z + cz,
                        cx * n_yz + cy * self.n_nodes_z + (cz + 1),
                        (cx + 1) * n_yz + cy * self.n_nodes_z + (cz + 1),
                        cx * n_yz + (cy + 1) * self.n_nodes_z + (cz + 1),
                        (cx + 1) * n_yz + (cy + 1) * self.n_nodes_z + (cz + 1),
                    ]
                    self._cell_nodes.append(nids)

        # 【gather 前向】cell 角点 id 的张量化副本 (n_cells, 8)，与 _cell_nodes 顺序一致
        n_cells_all = n_cells_x * n_cells_y * n_cells_z
        self.register_buffer('_cell_nodes_t',
                             torch.tensor(self._cell_nodes, dtype=torch.long).reshape(n_cells_all, 8),
                             persistent=False)

        # 【gather 前向】全量堆叠权重缓存: None 表示失效, 首次前向时惰性重建。
        # 训练器在每个 optimizer.step() 后必须调用 invalidate_weight_cache()。
        # 缓存张量保留在计算图内 (torch.stack), 梯度经 split 自动流回各节点参数。
        self._gc = None
        # eval_mode: 'gather' (默认, 大算例) / 'grouped' (旧逐 cell 分组路径, 小算例对照)
        assert eval_mode in ('gather', 'grouped')
        self.eval_mode = eval_mode
        self.gather_sub_chunk = int(gather_sub_chunk)

    def invalidate_weight_cache(self):
        """优化步之后调用：参数已变，全量堆叠权重缓存失效。"""
        self._gc = None

    def load_state_dict(self, state_dict, strict=True, assign=False):
        # Stacked tensors are copies, not views of parameters. In particular,
        # the frozen model_old cache otherwise keeps the first source forever.
        self.invalidate_weight_cache()
        if self.local_polynomial:
            keys=[f'node_nets.{i}.poly_weight' for i in range(self.n_nodes)]
            if all(key not in state_dict for key in keys):
                # Explicit zero-extension of a legacy network, not a partial
                # checkpoint repair. Partially missing new weights stay errors.
                state_dict=state_dict.copy()
                for key,net in zip(keys,self.node_nets):state_dict[key]=torch.zeros_like(net.poly_weight)
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def __deepcopy__(self, memo):
        # 缓存张量带 autograd 图, deepcopy 前丢弃, 拷贝体惰性重建即可。
        # 注意: nn.Module 没有 __deepcopy__ 方法, 必须手工逐字段拷贝
        # (默认 deepcopy 会走 __reduce_ex__, 但此处需特殊处理 _gc 缓存)。
        cls = self.__class__
        result = cls.__new__(cls)
        memo[id(self)] = result
        for key, value in self.__dict__.items():
            if key == '_gc':
                setattr(result, key, None)
            else:
                setattr(result, key, copy.deepcopy(value, memo))
        return result

    def _build_gather_cache(self):
        """把 n_nodes 个节点网络的权重按【结构组】分别堆叠成大张量（每优化步只做一次）。

        同构时只有 1 组, 行为与原版完全一致; 异构 (node_specs) 时每组一份
        堆叠缓存 + 全局->组内局部 id 映射, 前向按角点分组路由。
        结构: B (Ng,6,f/2); Ws[l] (Ng,out,in); bs[l] (Ng,out); Wh (Ng,1,h); bh (Ng,1)
        全部经 torch.stack 保持在计算图内 → backward 时梯度 split 回各节点参数。
        """
        nets = self.node_nets
        dev = nets[0].embed.B.device
        # 强制在 grad 上下文堆叠: 若首次前向发生在 no_grad 评估中,
        # 缓存仍携带计算图, 不会被"无梯度缓存"污染后续训练步。
        with torch.enable_grad():
            self._gc = []
            for ids in self._arch_groups:
                id_t = torch.as_tensor(ids, dtype=torch.long, device=dev)
                B = torch.stack([nets[i].embed.B for i in ids])
                n_linear = len(nets[ids[0]].backbone) // 2
                Ws, bs = [], []
                for l in range(n_linear):
                    weights=torch.stack([nets[i].backbone[2 * l].weight for i in ids])
                    if l==0 and self.local_polynomial:
                        weights=torch.cat((weights,torch.stack([nets[i].poly_weight for i in ids])),dim=-1)
                    Ws.append(weights)
                    bs.append(torch.stack([nets[i].backbone[2 * l].bias for i in ids]))
                Wh = torch.stack([nets[i].head.weight for i in ids])
                bh = torch.stack([nets[i].head.bias for i in ids])
                # 全局节点 id -> 组内局部 id (-1 表示不属于本组)
                local = torch.full((self.n_nodes,), -1, dtype=torch.long, device=dev)
                local[id_t] = torch.arange(len(ids), dtype=torch.long, device=dev)
                self._gc.append((B, Ws, bs, Wh, bh, local))
        self._gc = tuple(self._gc)

    def _gather_group_rows(self, rows, inp_flat, Wk_flat, B, Ws, bs, Wh, bh, local, cn_flat):
        """对属于同一结构组的角点行 (rows, LongTensor) 做一次大 bmm 前向。

        全程 index_select / index_put (无布尔索引 → 无 GPU 同步);
        返回每行的加权贡献 softplus(ψ_corner) × w_tri (经 checkpoint 调用)。
        """
        if getattr(self, 'node_batched_execution', False):
            return self._node_batched_group_rows(rows,inp_flat,Wk_flat,B,Ws,bs,Wh,bh,local,cn_flat)
        inp_g = inp_flat.index_select(0, rows)                  # (m, 6)
        lids = local.index_select(0, cn_flat.index_select(0, rows))  # (m,)
        B_g = B.index_select(0, lids)                           # (m, 6, f/2)
        proj = 2.0 * np.pi * torch.einsum('ni,nij->nj', inp_g, B_g)
        h = torch.cat([torch.sin(proj), torch.cos(proj), inp_g], dim=-1)   # (m, f+6)
        if self.local_polynomial:
            ids=cn_flat.index_select(0,rows)
            poly=local_quadratics((inp_g[:,:3]-self._poly_centres[ids])*self._poly_scales[ids])
            h=torch.cat((h,poly),dim=-1)
        for W, b in zip(Ws, bs):
            W_g = W.index_select(0, lids)                       # (m, out, in)
            b_g = b.index_select(0, lids)                       # (m, out)
            h = torch.baddbmm(b_g.unsqueeze(1), h.unsqueeze(1),
                              W_g.transpose(1, 2)).squeeze(1)
            h = torch.tanh(h)
        Wh_g = Wh.index_select(0, lids)                         # (m, 1, h)
        bh_g = bh.index_select(0, lids)                         # (m, 1)
        raw = torch.baddbmm(bh_g.unsqueeze(1), h.unsqueeze(1),
                            Wh_g.transpose(1, 2)).reshape(-1)
        return F.softplus(raw) * Wk_flat.index_select(0, rows)  # (m,)

    def _node_batched_group_rows(self,rows,inp_flat,Wk_flat,B,Ws,bs,Wh,bh,local,cn_flat):
        """Reuse each node's weights across its samples; power-of-two padded buckets.

        Optional execution path only: parameters, interpolation and constraints unchanged.
        Padding is discarded before returning, so contributes no loss or gradients.
        """
        lids=local[cn_flat[rows]]
        order=torch.argsort(lids,stable=True)
        nodes,counts=torch.unique_consecutive(lids[order],return_counts=True)
        starts=counts.cumsum(0)-counts
        owner=torch.repeat_interleave(torch.arange(len(nodes),device=rows.device),counts)
        slot=torch.arange(len(rows),device=rows.device)-torch.repeat_interleave(starts,counts)
        result=inp_flat.new_zeros(len(rows))
        buckets=torch.ceil(torch.log2(counts.float())).long()
        for exponent in torch.unique(buckets).tolist():
            node_ix=torch.nonzero(buckets==exponent,as_tuple=True)[0]
            mapping=torch.full((len(nodes),),-1,device=rows.device,dtype=torch.long)
            mapping[node_ix]=torch.arange(len(node_ix),device=rows.device)
            selected=torch.nonzero(mapping[owner]>=0,as_tuple=True)[0]
            bindex=mapping[owner[selected]];sindex=slot[selected]
            original=order[selected];actual_rows=rows[original]
            pad=2**exponent
            inp=inp_flat.new_zeros((len(node_ix),pad,6))
            inp[bindex,sindex]=inp_flat[actual_rows]
            ids=nodes[node_ix]
            proj=2.0*np.pi*torch.bmm(inp,B[ids])
            h=torch.cat((torch.sin(proj),torch.cos(proj),inp),dim=-1)
            if self.local_polynomial:
                poly=inp.new_zeros((len(node_ix),pad,6))
                global_ids=cn_flat[actual_rows]
                vals=local_quadratics((inp_flat[actual_rows,:3]-self._poly_centres[global_ids])*self._poly_scales[global_ids])
                poly[bindex,sindex]=vals
                h=torch.cat((h,poly),dim=-1)
            for W,b in zip(Ws,bs):
                h=torch.tanh(torch.baddbmm(b[ids,None,:],h,W[ids].transpose(1,2)))
            raw=torch.baddbmm(bh[ids,None,:],h,Wh[ids].transpose(1,2)).squeeze(-1)
            result[original]=F.softplus(raw[bindex,sindex])*Wk_flat[actual_rows]
        return result

    def _forward_node_interp_gather(self, x, y, z, mu_x, mu_y, mu_z):
        """Gather-batched trilinear forward: 无 cell 分组 Python 循环。

        与 grouped 路径数学严格等价 (同一组矩阵乘), 差别仅在执行方式:
        权重每优化步堆叠一次缓存, 前向按角点 id gather 后整批 bmm。
        异构 (node_specs): 全部角点行按结构组 argsort 一次, 每组连续分块
        bmm 后按原行号 scatter 回贡献缓冲区, 全程仅 bincount 一次 GPU 同步
        (布尔索引 / .any() 都会隐式同步, 已规避)。
        """
        if self._gc is None:
            self._build_gather_cache()
        gc_groups = self._gc
        node_group = self._node_group

        idx_x, idx_y, idx_z = self._get_grid_idx(x, y, z)
        x0 = self.nodes_x_tensor[idx_x]; x1 = self.nodes_x_tensor[idx_x + 1]
        y0 = self.nodes_y_tensor[idx_y]; y1 = self.nodes_y_tensor[idx_y + 1]
        z0 = self.nodes_z_tensor[idx_z]; z1 = self.nodes_z_tensor[idx_z + 1]
        dx = x1 - x0 + 1e-12; dy = y1 - y0 + 1e-12; dz = z1 - z0 + 1e-12
        w_x0 = (x1 - x) / dx; w_x1 = (x - x0) / dx
        w_y0 = (y1 - y) / dy; w_y1 = (y - y0) / dy
        w_z0 = (z1 - z) / dz; w_z1 = (z - z0) / dz
        Wk = torch.stack([                          # (N, 8), 与 _cell_nodes k=0..7 对齐
            w_x0 * w_y0 * w_z0, w_x1 * w_y0 * w_z0,
            w_x0 * w_y1 * w_z0, w_x1 * w_y1 * w_z0,
            w_x0 * w_y0 * w_z1, w_x1 * w_y0 * w_z1,
            w_x0 * w_y1 * w_z1, w_x1 * w_y1 * w_z1,
        ], dim=1)

        n_cells_y = self.n_nodes_y - 1
        n_cells_z = self.n_nodes_z - 1
        cell_id = idx_x * (n_cells_y * n_cells_z) + idx_y * n_cells_z + idx_z
        cn = self._cell_nodes_t[cell_id]            # (N, 8)

        N = x.shape[0]
        M = max(64, self.gather_sub_chunk) * 8      # 子块行数 (角点行)
        inp = torch.stack([x, y, z, mu_x, mu_y, mu_z], dim=-1)   # (N, 6)
        inp = inp * self.node_nets[0].coord_in_scale             # 归一化（全网同 domain）
        cn_flat = cn.reshape(-1)                    # (N*8,)
        cls = node_group[cn_flat]                   # (N*8,) 结构组号
        order = torch.argsort(cls)                  # (N*8,) 按组排序
        counts = torch.bincount(cls, minlength=len(gc_groups)).tolist()  # 唯一一次同步
        inp_flat = inp.unsqueeze(1).expand(N, 8, 6).reshape(N * 8, 6)
        Wk_flat = Wk.reshape(N * 8)
        contrib = torch.empty(N * 8, device=x.device, dtype=torch.float32)

        start = 0
        for g, cnt in enumerate(counts):
            rows_g = order[start:start + cnt]
            start += cnt
            if cnt == 0:
                continue
            B, Ws, bs, Wh, bh, local = gc_groups[g]
            group_chunk=cnt if getattr(self,'node_batched_execution',False) else M
            for s in range(0, cnt, group_chunk):
                rows = rows_g[s:s + group_chunk]
                if self.use_checkpoint and self.training:
                    contrib[rows] = cp.checkpoint(
                        self._gather_group_rows, rows, inp_flat, Wk_flat,
                        B, Ws, bs, Wh, bh, local, cn_flat, use_reentrant=False)
                else:
                    contrib[rows] = self._gather_group_rows(
                        rows, inp_flat, Wk_flat, B, Ws, bs, Wh, bh, local, cn_flat)
        return contrib.reshape(N, 8).sum(dim=1)     # (N,)


    @property
    def shared_net(self):
        return self

    def _get_grid_idx(self, x, y, z):
        if len(self.interfaces_x) > 0:
            idx_x = torch.searchsorted(self.interfaces_x_tensor, x, side='left')
        else:
            idx_x = torch.zeros_like(x, dtype=torch.long)
        if len(self.interfaces_y) > 0:
            idx_y = torch.searchsorted(self.interfaces_y_tensor, y, side='left')
        else:
            idx_y = torch.zeros_like(y, dtype=torch.long)
        if len(self.interfaces_z) > 0:
            idx_z = torch.searchsorted(self.interfaces_z_tensor, z, side='left')
        else:
            idx_z = torch.zeros_like(z, dtype=torch.long)
        return idx_x, idx_y, idx_z

    # ============================================================
    # 【v2 核心】cell 内 8 角点网络的批量 bmm 前向
    # ============================================================
    def _forward_cell_batched(self, nids, x, y, z, mu_x, mu_y, mu_z):
        """对某一 cell 的 n_c 行，一次算出其 8 个角点网络的输出。

        输入:  nids — 8 个角点节点 id（与三线性权重 k=0..7 对齐）
               x..mu_z — (n_c,)
        输出:  (8, n_c)，第 k 行为第 k 个角点网络的 softplus 输出。

        与 v1 逐网独立 forward 是同一组矩阵乘：
          h0 = [sin(2π xB_n), cos(2π xB_n)]  （B_n 为各网独立 Fourier 矩阵）
          h_{l+1} = tanh(W_{n,l} h_l + b_{n,l})
          out_n = softplus(W_{n,head} h_L + b_{n,head})
        仅将 8 个网的同形算子 stack 后用 bmm/baddbmm 批量执行，零填充。
        """
        n8 = len(nids)
        nets = self.node_nets

        # 异构 (node_specs): 8 个角点网络结构不一致时无法 stack,
        # 回退到逐角点独立前向 (v1 数学, 仅影响 grouped 对照路径)
        if any(nets[n]._spec != nets[nids[0]]._spec for n in nids[1:]):
            outs = [self.node_nets[n](x, y, z, mu_x, mu_y, mu_z) for n in nids]
            return torch.stack(outs, dim=0)            # (8, n_c)

        inp = torch.stack([x, y, z, mu_x, mu_y, mu_z], dim=-1)   # (n_c, 6)
        inp_n = inp * nets[nids[0]].coord_in_scale               # 归一化（全网同 domain）
        h = inp_n.unsqueeze(0).expand(n8, -1, -1)                # (8, n_c, 6)

        # Fourier embedding（各网 B 独立，stack 后一次 bmm）
        B = torch.stack([nets[n].embed.B for n in nids])           # (8, 6, f/2)
        proj = 2.0 * np.pi * torch.bmm(h, B)                       # (8, n_c, f/2)
        h = torch.cat([torch.sin(proj), torch.cos(proj),
                       inp_n.unsqueeze(0).expand(n8, -1, -1)], dim=-1)  # (8, n_c, f+6)
        if self.local_polynomial:
            poly=local_quadratics((inp_n[None,:,:3]-self._poly_centres[nids,None,:])*self._poly_scales[nids,None,:])
            h=torch.cat((h,poly),dim=-1)

        # backbone：Sequential 内 Linear/Tanh 交替，偶数索引为 Linear
        n_linear = len(nets[nids[0]].backbone) // 2
        for l in range(n_linear):
            W = torch.stack([nets[n].backbone[2 * l].weight for n in nids])  # (8, out, in)
            if l==0 and self.local_polynomial:
                W=torch.cat((W,torch.stack([nets[n].poly_weight for n in nids])),dim=-1)
            b = torch.stack([nets[n].backbone[2 * l].bias for n in nids])    # (8, out)
            h = torch.baddbmm(b.unsqueeze(1), h, W.transpose(1, 2))
            h = torch.tanh(h)

        Wh = torch.stack([nets[n].head.weight for n in nids])        # (8, 1, hid)
        bh = torch.stack([nets[n].head.bias for n in nids])          # (8, 1)
        raw = torch.baddbmm(bh.unsqueeze(1), h, Wh.transpose(1, 2)).squeeze(-1)  # (8, n_c)
        return F.softplus(raw)

    def _forward_cell(self, nids, x, y, z, mu_x, mu_y, mu_z):
        """梯度检查点包装：仅保存 cell 输入，激活在 backward 时重算（与 v1 策略一致）"""
        if self.use_checkpoint and self.training:
            return cp.checkpoint(
                self._forward_cell_batched, nids, x, y, z, mu_x, mu_y, mu_z,
                use_reentrant=False
            )
        return self._forward_cell_batched(nids, x, y, z, mu_x, mu_y, mu_z)

    def _forward_node_interp(self, x, y, z, mu_x, mu_y, mu_z):
        """Trilinear interpolation of 8 corner node networks.

        eval_mode='gather':  无分组 gather-bmm 批量前向 (大算例默认)；
        eval_mode='grouped': 逐 cell 分组 bmm 前向 (旧路径, 小算例对照)。

        两条路径数学严格等价：同一 argsort 分组 / 同一组矩阵乘。
        """
        if getattr(self, 'eval_mode', 'grouped') == 'gather' and x.numel() > 0:
            return self._forward_node_interp_gather(x, y, z, mu_x, mu_y, mu_z)
        return self._forward_node_interp_grouped(x, y, z, mu_x, mu_y, mu_z)

    def _forward_node_interp_grouped(self, x, y, z, mu_x, mu_y, mu_z):
        """Trilinear interpolation of 8 corner node networks (cell-batched bmm).

        与 v1 的按 cell 分组版本严格等价：
          - 同一 argsort + bincount 分组（每次调用 1 次 GPU 同步）；
          - 组内由"8 次独立小前向"改为"1 次 (8, n_c, ·) bmm 批量前向"，
            FLOPs 不变，kernel 数降约一个量级。
        """
        idx_x, idx_y, idx_z = self._get_grid_idx(x, y, z)
        x0 = self.nodes_x_tensor[idx_x]
        x1 = self.nodes_x_tensor[idx_x + 1]
        y0 = self.nodes_y_tensor[idx_y]
        y1 = self.nodes_y_tensor[idx_y + 1]
        z0 = self.nodes_z_tensor[idx_z]
        z1 = self.nodes_z_tensor[idx_z + 1]

        dx = x1 - x0 + 1e-12
        dy = y1 - y0 + 1e-12
        dz = z1 - z0 + 1e-12

        w_x0 = (x1 - x) / dx
        w_x1 = (x - x0) / dx
        w_y0 = (y1 - y) / dy
        w_y1 = (y - y0) / dy
        w_z0 = (z1 - z) / dz
        w_z1 = (z - z0) / dz

        n_cells_y = self.n_nodes_y - 1
        n_cells_z = self.n_nodes_z - 1
        n_cells = (self.n_nodes_x - 1) * n_cells_y * n_cells_z
        cell_id = idx_x * (n_cells_y * n_cells_z) + idx_y * n_cells_z + idx_z

        order = torch.argsort(cell_id)
        counts = torch.bincount(cell_id, minlength=n_cells).tolist()  # 每次调用唯一一次同步

        psi = torch.zeros_like(x)
        start = 0
        for c in range(n_cells):
            cnt = counts[c]
            if cnt == 0:
                continue
            sel = order[start:start + cnt]
            start += cnt

            xs = x[sel]; ys = y[sel]; zs = z[sel]
            mxs = mu_x[sel]; mys = mu_y[sel]; mzs = mu_z[sel]
            out = self._forward_cell(self._cell_nodes[c], xs, ys, zs, mxs, mys, mzs)  # (8, cnt)

            wx0 = w_x0[sel]; wx1 = w_x1[sel]
            wy0 = w_y0[sel]; wy1 = w_y1[sel]
            wz0 = w_z0[sel]; wz1 = w_z1[sel]

            # 三线性权重堆叠，与 _cell_nodes 的 k=0..7 顺序一一对应
            Wk = torch.stack([
                wx0 * wy0 * wz0, wx1 * wy0 * wz0,
                wx0 * wy1 * wz0, wx1 * wy1 * wz0,
                wx0 * wy0 * wz1, wx1 * wy0 * wz1,
                wx0 * wy1 * wz1, wx1 * wy1 * wz1,
            ])  # (8, cnt)
            p = (Wk * out).sum(dim=0)

            psi = psi.scatter(0, sel, p)
        return psi

    def _hermite_weight(self, coord, face):
        """Standard Single Hermite: h(t) = (1-t)^2 * (1+2t) = 1 - 3t^2 + 2t^3"""
        if face == 'left':
            tau = torch.clamp(coord / self.delta, 0.0, 1.0)
        elif face == 'right':
            tau = torch.clamp((self.x_end - coord) / self.delta, 0.0, 1.0)
        elif face == 'bottom':
            tau = torch.clamp(coord / self.delta, 0.0, 1.0)
        elif face == 'top':
            tau = torch.clamp((self.y_end - coord) / self.delta, 0.0, 1.0)
        elif face == 'front':
            tau = torch.clamp(coord / self.delta, 0.0, 1.0)
        elif face == 'back':
            tau = torch.clamp((self.z_end - coord) / self.delta, 0.0, 1.0)
        return (1.0 - tau) ** 2 * (1.0 + 2.0 * tau)

    def _compute_vacuum_g(self, x, y, z, mu_x, mu_y, mu_z):
        """真空修正分发器：vacuum_mode='ie' 走 v2 IE 方案；'char' 走特征投影方案；
        'ray' 走训练器侧射线源积分闭式（模型不做任何硬真空修正，入射方向
        由训练器用解析特征解替换，故此处恒返回 0）；
        'none' = 真空完全软化（配合 bc_mode='vacuum_soft'，真空面由软损失约束，
        界面/反射保持 hard，模型不做真空修正，恒返回 0）。"""
        if self.vacuum_mode == 'exact_char':
            from exact_vacuum_lifting import exact_vacuum_correction
            return exact_vacuum_correction(self,x,y,z,mu_x,mu_y,mu_z)
        if self.vacuum_mode == 'char':
            return self._compute_vacuum_g_char(x, y, z, mu_x, mu_y, mu_z)
        if self.vacuum_mode in ('ray', 'none'):
            return torch.zeros_like(x)
        return self._compute_vacuum_g_ie(x, y, z, mu_x, mu_y, mu_z)

    def _compute_vacuum_g_char(self, x, y, z, mu_x, mu_y, mu_z):
        """【v3】特征投影真空修正：沿 -Ω 回溯首次碰到的真空面，单项解析衰减。

        数学形式（对每个真空面 f）：
            t_f   = (x_a - v_f) / μ_a        —— 沿射线回溯到面 f 的距离（t>0 为入射）
            x_b^f = x - t_f Ω                —— 特征投影点（仍在面 f 上）
            w_f   = softmax(-t_f / T)        —— 光滑最小：选取首次碰到的面
            g     = -Σ_f  w_f · I_f · exp(-σ_t(r) t_f) · ψ_NN(x_b^f, Ω)

        理论性质：
          - 边界精确：点在面 f 上时 t_f=0 ⇒ x_b=x、exp=1、Σw=1 ⇒ g=-ψ ⇒ ψ_out≡0；
            棱/角处多个 t=0 的等值分支投影点相同、权重等值混合，精确性自动成立，
            无需 Inclusion-Exclusion 高阶项（IE 机制整体退役）；
          - 切换面（t_f = t_g）上两分支投影点与权重严格相等 ⇒ C0 连续，
            softmax 光滑化不引入任何等值误差，仅消除导数折痕；
          - 权重 exp(-σ_t t) 即边界层渐近解的解析衰减，人工 δ 参数消失；
          - 每方向仅单项修正，边界误差广播源从 IE 的最多 7 个投影点降为 1 个；
          - σ_t 取点 x 所在区域值（衰减长度 ≪ 区域尺寸，跨界面误差可忽略）。
        """
        ind_eps = 0.001      # 入射指示光滑化（求积 min|μ|=0.2666，完全饱和）
        T = self.vacuum_char_T
        w_cut = 1e-4         # 活跃点截断阈值
        NEG_BIG = 1e30

        coords = (x, y, z)
        mus = (mu_x, mu_y, mu_z)
        ends = (self.x_end, self.y_end, self.z_end)
        bcs = ((self.bc_left, self.bc_right),
               (self.bc_bottom, self.bc_top),
               (self.bc_front, self.bc_back))

        # (axis, val, s)：s=+1 上端面（法向 +a），s=-1 下端面（法向 -a）
        faces = []
        for a in range(3):
            if bcs[a][0] == 'V':
                faces.append((a, 0.0, -1.0))
            if bcs[a][1] == 'V':
                faces.append((a, float(ends[a]), 1.0))
        if not faces:
            return torch.zeros_like(x)
        nF = len(faces)

        # 区域界面平面（用于沿射线的光程分段积分）
        plane_lists = (self.interfaces_x, self.interfaces_y, self.interfaces_z)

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
        # 候选面必须同时满足：(i) t>=0（沿 -Ω 碰到该面；t=0 即点在面上）；
        # (ii) 对该面入射（I>0.5）。出射面必须排除在 softmax 分权之外——
        # 否则角点处 t=0 并列时出射面会稀释归一性（Σcoef<1，面上不归零）。
        incoming = (I_inc > 0.5)
        t_cand = torch.where((t_raw > -1e-9) & incoming,
                             torch.clamp(t_raw, min=0.0),
                             torch.full_like(t_raw, NEG_BIG))

        # 光滑最小面选择（等值分支严格等值 ⇒ 不破坏精确性）
        logits = -t_cand / T
        logits = logits - logits.max(dim=0, keepdim=True).values    # 数值稳定
        w_sel = torch.softmax(logits, dim=0)                        # (F, N)

        # 光程 τ = ∫_0^{t_f} σ_t(x - sΩ) ds：按界面平面沿射线分段精确积分。
        # 关键性质：τ 关于点位置连续（σ_t 的跳变被路径积分平滑），
        # 保证 g 在材料界面上连续（直接用点区域 σ_t 会破坏界面连续性）。
        t_valid = torch.where(t_cand < 0.5 * NEG_BIG, t_cand,
                              torch.zeros_like(t_cand))             # (F, N)
        events = [torch.zeros_like(t_valid), t_valid]
        for a in range(3):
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

        # 各段中点坐标 → 所在区域 → σ_t
        X_mid = x.unsqueeze(0).unsqueeze(-1) - seg_mid * mu_x.unsqueeze(0).unsqueeze(-1)
        Y_mid = y.unsqueeze(0).unsqueeze(-1) - seg_mid * mu_y.unsqueeze(0).unsqueeze(-1)
        Z_mid = z.unsqueeze(0).unsqueeze(-1) - seg_mid * mu_z.unsqueeze(0).unsqueeze(-1)
        ix, iy, iz = self._get_grid_idx(
            X_mid.reshape(-1).clamp(0.0, self.x_end),
            Y_mid.reshape(-1).clamp(0.0, self.y_end),
            Z_mid.reshape(-1).clamp(0.0, self.z_end))
        rid_seg = (ix * ((self.n_nodes_y - 1) * (self.n_nodes_z - 1))
                   + iy * (self.n_nodes_z - 1) + iz)
        sig_seg = self.sigma_t[rid_seg].view_as(seg_len)            # (F, N, K-1)
        tau = (sig_seg * seg_len).sum(dim=-1)                       # (F, N)

        decay = torch.exp(-tau)
        coef = w_sel * decay * I_inc                                # (F, N)

        active = coef.max(dim=0).values > w_cut
        if not active.any():
            return torch.zeros_like(x)

        idx_act = active.nonzero(as_tuple=True)[0]
        n = idx_act.shape[0]
        t_a = t_cand[:, active]                                     # (F, n)
        coef_a = coef[:, active]
        t_proj = torch.where(t_a < 0.5 * NEG_BIG, t_a, torch.zeros_like(t_a))

        xa_a = x[active]; ya_a = y[active]; za_a = z[active]
        mxa_a = mu_x[active]; mya_a = mu_y[active]; mza_a = mu_z[active]

        # 特征投影点 x_b^f = x - t_f Ω（无效面 t_proj=0，coef=0 不影响结果）
        # clamp 保护：非首选面（w_sel≈0）的投影可能切向出界，防止 searchsorted 越界；
        # 首选面由凸性保证在域内，clamp 对其是恒等操作
        Xb = (xa_a.unsqueeze(0) - t_proj * mxa_a.unsqueeze(0)).clamp(0.0, self.x_end)
        Yb = (ya_a.unsqueeze(0) - t_proj * mya_a.unsqueeze(0)).clamp(0.0, self.y_end)
        Zb = (za_a.unsqueeze(0) - t_proj * mza_a.unsqueeze(0)).clamp(0.0, self.z_end)

        # 所有面投影合并成一次插值调用（与 v2 一阶项相同的批处理策略）
        psi_b = self._forward_node_interp(
            Xb.reshape(-1), Yb.reshape(-1), Zb.reshape(-1),
            mxa_a.repeat(nF), mya_a.repeat(nF), mza_a.repeat(nF)
        ).view(nF, n)                                               # (F, n)

        g_act = -(coef_a * psi_b).sum(dim=0)                        # (n,)

        g = torch.zeros_like(x)
        return g.scatter(0, idx_act, g_act)

    def _compute_vacuum_g_ie(self, x, y, z, mu_x, mu_y, mu_z):
        """Inclusion–Exclusion 多项真空修正（与 2D 逻辑严格对齐，扩展至三阶）。

        g = -Σ_f   w_f I_f ψ(x_f)
            +Σ_{f<g}  w_f w_g I_f I_g ψ(x_{fg})
            -Σ_{f<g<h} w_f w_g w_h I_f I_g I_h ψ(x_{fgh})

          x_f   : 点向真空面 f 的正交投影
          x_{fg}: 点向棱 f∩g 的投影（两轴取面坐标）
          x_{fgh}: 三面角点
          I_f   : 对面 f 的入射指示 sigmoid(-μ·n/eps)

        数学性质：
          - 真空面/棱/角上 w=1，IE 求和恰为 -ψ ⇒ ψ_out=0 精确成立；
          - 棱管内双重入射方向获得乘积型修正（替代原 max 单项投影），
            消除角平分面上的不可微折痕与错误投影；
          - 一阶项所有面投影合并为一次插值调用；棱/角项仅在各自
            mask 内评估，代价可忽略。
        """
        eps = 0.001

        # (eta, axis, val, I_face)   axis: 0=x, 1=y, 2=z；val 为该面坐标标量
        faces = []
        if self.bc_left == 'V':
            faces.append((self._hermite_weight(x, 'left'), 0, 0.0,
                          torch.sigmoid(mu_x / eps)))
        if self.bc_right == 'V':
            faces.append((self._hermite_weight(x, 'right'), 0, float(self.x_end),
                          torch.sigmoid(-mu_x / eps)))
        if self.bc_bottom == 'V':
            faces.append((self._hermite_weight(y, 'bottom'), 1, 0.0,
                          torch.sigmoid(mu_y / eps)))
        if self.bc_top == 'V':
            faces.append((self._hermite_weight(y, 'top'), 1, float(self.y_end),
                          torch.sigmoid(-mu_y / eps)))
        if self.bc_front == 'V':
            faces.append((self._hermite_weight(z, 'front'), 2, 0.0,
                          torch.sigmoid(mu_z / eps)))
        if self.bc_back == 'V':
            faces.append((self._hermite_weight(z, 'back'), 2, float(self.z_end),
                          torch.sigmoid(-mu_z / eps)))
        if not faces:
            return torch.zeros_like(x)

        nF = len(faces)
        W = torch.stack([f[0] for f in faces])                     # (F, N)
        # Keep the entire compact support. A positive cutoff both introduces
        # an interior jump and breaks IE cancellation on neighbouring faces.
        active = W.max(dim=0).values > 0.0
        if not active.any():
            return torch.zeros_like(x)

        idx_act = active.nonzero(as_tuple=True)[0]
        xa, ya, za = x[active], y[active], z[active]
        mxa, mya, mza = mu_x[active], mu_y[active], mu_z[active]
        Wa = W[:, active]                                          # (F, n)
        Ia = torch.stack([f[3] for f in faces])[:, active]         # (F, n)
        n = xa.shape[0]

        def proj_points(idxs):
            """构造 idxs 所列面交集（面/棱/角）的投影点坐标"""
            xs, ys, zs = xa.clone(), ya.clone(), za.clone()
            for fi in idxs:
                ax, val = faces[fi][1], faces[fi][2]
                if ax == 0:
                    xs = torch.full_like(xs, val)
                elif ax == 1:
                    ys = torch.full_like(ys, val)
                else:
                    zs = torch.full_like(zs, val)
            return xs, ys, zs

        g_act = torch.zeros_like(xa)

        # ---- 一阶项：所有面投影合并成一次插值调用 ----
        pts = [proj_points([fi]) for fi in range(nF)]
        Xc = torch.cat([p[0] for p in pts])
        Yc = torch.cat([p[1] for p in pts])
        Zc = torch.cat([p[2] for p in pts])
        psi_b = self._forward_node_interp(
            Xc, Yc, Zc,
            mxa.repeat(nF), mya.repeat(nF), mza.repeat(nF)
        ).view(nF, n)
        g_act = g_act - (Wa * Ia * psi_b).sum(dim=0)

        # ---- 二阶项（棱）：仅异轴面对可相交 ----
        for i in range(nF):
            for j in range(i + 1, nF):
                if faces[i][1] == faces[j][1]:
                    continue  # 同轴相对两面不可能同时活跃
                mask = (Wa[i] > 0.0) & (Wa[j] > 0.0)
                if not mask.any():
                    continue
                xs, ys, zs = proj_points([i, j])
                psi_e = self._forward_node_interp(
                    xs[mask], ys[mask], zs[mask],
                    mxa[mask], mya[mask], mza[mask])
                corr = (Wa[i] * Wa[j] * Ia[i] * Ia[j])[mask] * psi_e
                g_act = g_act.scatter_add(
                    0, mask.nonzero(as_tuple=True)[0], corr)

        # ---- 三阶项（角）：仅三轴齐全的三面组合 ----
        for i in range(nF):
            for j in range(i + 1, nF):
                for k in range(j + 1, nF):
                    if len({faces[i][1], faces[j][1], faces[k][1]}) < 3:
                        continue
                    mask = (Wa[i] > 0.0) & (Wa[j] > 0.0) & (Wa[k] > 0.0)
                    if not mask.any():
                        continue
                    xs, ys, zs = proj_points([i, j, k])
                    psi_c = self._forward_node_interp(
                        xs[mask], ys[mask], zs[mask],
                        mxa[mask], mya[mask], mza[mask])
                    corr = (Wa[i] * Wa[j] * Wa[k]
                            * Ia[i] * Ia[j] * Ia[k])[mask] * psi_c
                    g_act = g_act.scatter_add(
                        0, mask.nonzero(as_tuple=True)[0], -corr)

        g = torch.zeros_like(x)
        return g.scatter(0, idx_act, g_act)

    def _apply_bc_hard(self, psi_free, x, y, z, mu_x, mu_y, mu_z):
        """Apply vacuum + reflective BC.

        【v2：反射合并评估】v1 对 7 个镜像方向组合分别调用
        _forward_node_interp + _compute_vacuum_g（最多 14 次插值前向）；
        v2 把所有组合的点集 cat 成 1 次插值 + 1 次 vacuum_g，
        再按 Hermite 混合权重 index_add_ 累加，数学上与 v1 逐项相同。
        """
        # 1. Vacuum BC
        if self.vacuum_mode == 'exact_char':
            # Split form, algebraically identical to psi_free - exp(-tau) N(x_b)
            # but free of the catastrophic cancellation of two O(N) values in
            # the boundary layer:
            #   psi = (N(x) - N(x_b)) + (1 - exp(-tau)) * N(x_b)
            # Both terms are O(depth), so no leading digits are lost and the
            # float32 negativity observed at 1e-4..1e-1 cm depth disappears.
            from exact_vacuum_lifting import exact_vacuum_parts
            incoming, one_minus_decay = exact_vacuum_parts(self, x, y, z, mu_x, mu_y, mu_z)
            psi_out = (psi_free - incoming) + one_minus_decay * incoming
        elif self.vacuum_mode == 'product':
            # Product hard boundary: psi = b(x,Omega) * N(x,Omega), b = 1 - exp(-tau).
            # Enforces zero incoming flux but does not preserve the streaming operator.
            from exact_vacuum_lifting import product_boundary_factor
            psi_out = psi_free * product_boundary_factor(self, x, y, z, mu_x, mu_y, mu_z)
        else:
            g = self._compute_vacuum_g(x, y, z, mu_x, mu_y, mu_z)
            psi_out = psi_free + g

        # 2. Reflective BC blending weights
        alpha_x = torch.zeros_like(x)
        alpha_y = torch.zeros_like(y)
        alpha_z = torch.zeros_like(z)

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
        if self.bc_front == 'R':
            alpha_z = torch.where(z < self.delta,
                                  torch.max(alpha_z, self._hermite_weight(z, 'front')), alpha_z)
        if self.bc_back == 'R':
            alpha_z = torch.where(z > self.z_end - self.delta,
                                  torch.max(alpha_z, self._hermite_weight(z, 'back')), alpha_z)

        mask_ref = (alpha_x > 0) | (alpha_y > 0) | (alpha_z > 0)
        if not mask_ref.any():
            return psi_out

        x_r = x[mask_ref]
        y_r = y[mask_ref]
        z_r = z[mask_ref]
        mx_r = mu_x[mask_ref]
        my_r = mu_y[mask_ref]
        mz_r = mu_z[mask_ref]
        ax = alpha_x[mask_ref]
        ay = alpha_y[mask_ref]
        az = alpha_z[mask_ref]

        psi_orig = psi_out[mask_ref].clone()

        # Trilinear blending weights (8 combinations)
        w000 = (1 - ax) * (1 - ay) * (1 - az)
        w100 = ax * (1 - ay) * (1 - az)
        w010 = (1 - ax) * ay * (1 - az)
        w001 = (1 - ax) * (1 - ay) * az
        w110 = ax * ay * (1 - az)
        w101 = ax * (1 - ay) * az
        w011 = (1 - ax) * ay * az
        w111 = ax * ay * az

        # 7 个镜像组合: (权重, flip_x, flip_y, flip_z)
        combos = [
            (w100, True,  False, False),
            (w010, False, True,  False),
            (w001, False, False, True),
            (w110, True,  True,  False),
            (w101, True,  False, True),
            (w011, False, True,  True),
            (w111, True,  True,  True),
        ]

        # 收集所有镜像评估点（与 v1 相同的 mask > 1e-6 截断）
        m_x, m_y, m_z = [], [], []
        m_mx, m_my, m_mz = [], [], []
        combo_idx, combo_w = [], []
        for w_c, fx, fy, fz in combos:
            mask_c = w_c > 1e-6
            if not mask_c.any():
                continue
            idx_c = mask_c.nonzero(as_tuple=True)[0]
            mx_m = mx_r[mask_c]
            my_m = my_r[mask_c]
            mz_m = mz_r[mask_c]
            if fx: mx_m = torch.abs(mx_m)
            if fy: my_m = torch.abs(my_m)
            if fz: mz_m = torch.abs(mz_m)
            m_x.append(x_r[mask_c]); m_y.append(y_r[mask_c]); m_z.append(z_r[mask_c])
            m_mx.append(mx_m); m_my.append(my_m); m_mz.append(mz_m)
            combo_idx.append(idx_c)
            combo_w.append(w_c[mask_c])

        psi_blend = w000 * psi_orig
        if m_x:
            # 一次合并插值 + 一次合并 vacuum_g（替代 v1 的 7×2 次调用）
            Xc = torch.cat(m_x); Yc = torch.cat(m_y); Zc = torch.cat(m_z)
            MXc = torch.cat(m_mx); MYc = torch.cat(m_my); MZc = torch.cat(m_mz)
            psi_m = self._forward_node_interp(Xc, Yc, Zc, MXc, MYc, MZc)
            g_m = self._compute_vacuum_g(Xc, Yc, Zc, MXc, MYc, MZc)
            psi_m = psi_m + g_m

            # 按组合拆分并加权重累加
            contrib = torch.zeros_like(psi_orig)
            start = 0
            for idx_c, w_c in zip(combo_idx, combo_w):
                n_c = idx_c.shape[0]
                contrib.index_add_(0, idx_c, w_c * psi_m[start:start + n_c])
                start += n_c
            psi_blend = psi_blend + contrib

        # Scatter blend back to full tensor
        idx_ref = mask_ref.nonzero(as_tuple=True)[0]
        psi_out = psi_out.scatter(0, idx_ref, psi_blend)

        return psi_out

    def forward(self, x, y, z, mu_x, mu_y, mu_z, keff=None, phi_old_interp=None):
        psi_free = self._forward_node_interp(x, y, z, mu_x, mu_y, mu_z)
        psi = self._apply_bc_hard(psi_free, x, y, z, mu_x, mu_y, mu_z)
        return psi
