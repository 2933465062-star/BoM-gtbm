"""ECM：误差感知上下文记忆（Error-aware Context Memory）。

一句话：把"最近几帧的原始 token"换成 K 个带可信度评分的记忆槽，
让模型读到的上下文天然是有损的、可被质疑的，而不是一份可信的真值。

四个零件（装成一个模块）：
    1. 记忆槽    —— 门控写入，把 F 帧压成 K 个槽（抄 TECO 的压缩思路）；
    2. 可信度 r  —— 每槽一个标量，映射成 D 维加性偏置；
    3. 扰动      —— 训练时槽被破坏概率 p = 1 - r * gamma^d（抄 VideoAR/GameNGen）；
    4. 自估      —— r 来自模型自己前向的置信度 EMA，不用真值误差（本项目改动）。

第 4 条是本模块与前人唯一的分界：
    训练与推理时 r 同源，没有"真值上下文下算出来的量迁移到 rollout 就失配"的问题。
    这正是不用 ERR-token 方案的原因。

本文件同时含单测（`python -m improve.ecm` 直接跑）：
    - 形状检查
    - 梯度检查
    - 破坏概率随距离单调、随可信度单调
"""

from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ECMConfig:
    slots: int = 8                  # 记忆槽个数 K
    d_model: int = 0                # 由 install 自动探测
    gamma: float = 0.85             # 距离衰减底数
    corr_scale: float = 0.6         # 破坏概率上限（p = corr_scale * (1 - r*gamma^d)）
    r_ema: float = 0.9              # 可信度 EMA 平滑系数
    bias_scale: float = 1.0         # 偏置强度
    stats: dict = field(default_factory=dict)


class ECMMemory(nn.Module):
    """K 个记忆槽 + 可信度头 + 逐帧偏置。

    输入 frame_feats: [B, F, D]，每帧 token 嵌入的均值池化。
    输出 slots: [B, K, D]；r: [B, K] in (0,1)。
    """

    def __init__(self, cfg: ECMConfig):
        super().__init__()
        d = cfg.d_model
        k = cfg.slots
        self.cfg = cfg
        # 槽的初始值（可学习）
        self.slot_init = nn.Parameter(torch.zeros(1, k, d))
        nn.init.normal_(self.slot_init, std=0.02)
        # 门控写入：一次吃一帧特征，更新 K 个槽（共享同一组权重）
        self.gru = nn.GRUCell(d, d)
        # 可信度头
        self.score = nn.Sequential(
            nn.Linear(d, max(8, d // 4)),
            nn.Tanh(),
            nn.Linear(max(8, d // 4), 1),
        )
        # r -> D 维加性偏置
        self.bias = nn.Linear(1, d)
        nn.init.zeros_(self.bias.weight)
        nn.init.zeros_(self.bias.bias)
        # 可信度 EMA 缓存（不参与梯度，随训练更新）
        self.register_buffer("r_ema_buf", torch.full((k,), 0.5))

    def forward(self, frame_feats: torch.Tensor):
        b, f, d = frame_feats.shape
        cfg = self.cfg
        slots = self.slot_init.expand(b, cfg.slots, d).contiguous()
        for t in range(f):
            # GRUCell 要求 [N, D]：把 B*K 摊平
            flat = slots.reshape(b * cfg.slots, d)
            step = frame_feats[:, t, :].unsqueeze(1).expand(b, cfg.slots, d).reshape(b * cfg.slots, d)
            slots = self.gru(step, flat).reshape(b, cfg.slots, d)
        r = torch.sigmoid(self.score(slots)).squeeze(-1)      # [B, K]
        return slots, r

    def slot_bias(self, slots: torch.Tensor, r: torch.Tensor):
        """槽嵌入 + 可信度偏置，得到可被注意力读到的 [B, K, D]。"""
        bias = self.bias(r.unsqueeze(-1))                      # [B,K,D]
        return slots + self.cfg.bias_scale * bias

    @torch.no_grad()
    def update_r_ema(self, r: torch.Tensor):
        """用本轮（模型自估）的 r 更新 EMA。r: [B, K]。"""
        m = self.cfg.r_ema
        self.r_ema_buf.mul_(m).add_(r.mean(0).detach() * (1 - m))

    def r_ema(self, b: int):
        return self.r_ema_buf.unsqueeze(0).expand(b, -1)


def corrupt_prob(r: torch.Tensor, dist: torch.Tensor, cfg: ECMConfig):
    """p = corr_scale * (1 - r * gamma^d)。

    r:    [B, K] 可信度（越可信越高）
    dist: [K]    槽到当前帧的距离步数（0 表示最近）
    """
    decay = cfg.gamma ** dist.float()
    p = cfg.corr_scale * (1.0 - r * decay.unsqueeze(0))
    return p.clamp(0.0, 1.0)


def corrupt_slots(slots: torch.Tensor, p: torch.Tensor, generator=None):
    """按概率 p 把槽替换成 batch 内其它样本的槽（保持分布，不引入 [MASK] 值域）。"""
    b, k, d = slots.shape
    keep = torch.rand(b, k, 1, device=slots.device, generator=generator) >= p.unsqueeze(-1)
    # 随机配对（roll 一下 batch 维），保证替换源来自同一 batch
    src = slots.roll(1, 0)
    out = torch.where(keep, slots, src)
    return out, keep


# ---------------------------------------------------------------- 单测
def _selftest():
    torch.manual_seed(0)
    cfg = ECMConfig(slots=8, d_model=32)
    mem = ECMMemory(cfg)
    b, f, d = 4, 8, 32
    feats = torch.randn(b, f, d, requires_grad=True)

    slots, r = mem(feats)
    assert slots.shape == (b, 8, d), slots.shape
    assert r.shape == (b, 8), r.shape
    assert (r > 0).all() and (r < 1).all(), "r 必须在 (0,1)"

    # 梯度能回流到帧特征与槽参数
    loss = slots.pow(2).mean() + r.mean()
    loss.backward()
    assert feats.grad is not None and feats.grad.abs().sum() > 0
    assert mem.gru.weight_ih.grad is not None

    # 偏置形状 & 初始为 0（不破坏 R1 权重加载）
    emb = mem.slot_bias(slots, r)
    assert emb.shape == slots.shape
    assert torch.allclose(emb, slots, atol=1e-6), "bias 初始必须为 0"

    # 破坏概率：距离越远越高
    dist = torch.arange(8)
    rr = torch.full((b, 8), 0.9)
    p = corrupt_prob(rr, dist, cfg)
    assert p[0, 0] < p[0, 1] < p[0, 3] < p[0, 7], p
    assert p.max() <= cfg.corr_scale + 1e-6

    # 破坏概率：可信度越低越高
    rr2 = torch.stack([torch.full((8,), 0.2), torch.full((8,), 0.95)])
    p2 = corrupt_prob(rr2, torch.zeros(8), cfg)
    assert p2[0, 0] > p2[1, 0], p2

    # 破坏：r 全高且距离近时几乎不破坏；r 全低时破坏显著
    high = torch.full((b, 8), 1.0)
    out_h, keep_h = corrupt_slots(slots, corrupt_prob(high, dist, cfg))
    low = torch.full((b, 8), 0.1)
    out_l, keep_l = corrupt_slots(slots, corrupt_prob(low, dist, cfg))
    assert keep_h.float().mean() > keep_l.float().mean()

    # EMA 更新
    mem.update_r_ema(r)
    assert not torch.allclose(mem.r_ema_buf, torch.full((8,), 0.5), atol=1e-3)

    # 参数量
    n = sum(p_.numel() for p_ in mem.parameters())
    print(f"ECM 参数量：{n/1e6:.3f} M")
    print("ECM SELFTEST OK")


if __name__ == "__main__":
    _selftest()
