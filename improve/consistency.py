"""一致性项：让"看真值历史"和"看自己生成历史"两条路，给出同一个判断。

为什么需要它：
    掺入自生成历史后，模型会同时见到两种输入分布。如果放任不管，
    它容易长成"两副面孔"：干净输入下很准，带误差输入下乱猜。
    这不是我们想要的鲁棒，而是分裂。

怎么约束（便宜做法，借鉴 Mean Teacher / BYOL 的"一路不反传"）：
    A 路：干净历史（真值），no_grad，只提供目标；
    B 路：自生成历史，正常反传；
    在**污染段之后**的若干帧上，把两路的隐状态各自 L2 归一化后取余弦距离。

为什么选"污染段之后"而不是序列末尾：
    污染段之后那几帧，两路的输入 token 完全相同（都是真值），
    唯一的差别就是"从哪段历史走过来的"。在这里要求两者一致，
    才是真正在约束"历史误差不该改变判断"；
    放在序列末尾，两路早就接收了同一批真值 token，差异已被冲淡，约束等于白给。

为什么用余弦而不是逐元素 MSE：
    隐层是 768 维，MSE 会被维数摊薄到 1e-3 量级，λ 失去意义；
    余弦距离与维数无关，量纲 [0,2]，λ 可以直接跨模型复用。

省钱的两个旋钮：
    every：每 N 次掺入才做一次双前向（默认 2，平均成本 +50%）；
    frames：只对齐污染段之后的若干帧（默认 4 帧 = 68 个位置），不是全序列。
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class ConsistencyConfig:
    lam: float = 0.0          # 0 表示关闭（等于方案1的原样行为）
    every: int = 2            # 每 N 次掺入做一次一致性
    frames: int = 4           # 污染段之后对齐的帧数
    eps: float = 1e-6


def slice_states(hidden_states, offset: int, width: int) -> torch.Tensor:
    """取最后一层隐层的 [offset, offset+width) 区间。"""
    h = hidden_states[-1]
    hi = min(h.shape[1], offset + width)
    if offset >= hi:
        return h[:, :0].float()
    return h[:, offset:hi].float()


def consistency_loss(h_clean, h_noisy, eps: float = 1e-6) -> torch.Tensor:
    """余弦距离（1 - cos）的均值；两路完全一致时为 0，取值 [0, 2]。"""
    a = F.normalize(h_clean.detach(), dim=-1, eps=eps)
    b = F.normalize(h_noisy, dim=-1, eps=eps)
    return (1.0 - (a * b).sum(dim=-1)).clamp_min(0.0).mean()


def invoke(original_forward, args, kwargs, mixed, cfg, offset, width, stats, log=print):
    """做一次"干净目标 + 掺入输入"的双前向，返回带一致性项的 outputs。"""
    clean_kwargs = dict(kwargs)
    clean_kwargs["labels"] = None
    clean_kwargs["output_hidden_states"] = True
    with torch.no_grad():
        out_clean = original_forward(*args, **clean_kwargs)

    hc = getattr(out_clean, "hidden_states", None)
    if hc is None:
        if not stats.get("warned_no_hidden"):
            log("[SHRT] 模型未返回 hidden_states，一致性项自动跳过。")
            stats["warned_no_hidden"] = True
        return None

    noisy_kwargs = dict(kwargs)
    noisy_kwargs["input_ids"] = mixed
    noisy_kwargs["output_hidden_states"] = True
    out_noisy = original_forward(*args, **noisy_kwargs)

    hn = getattr(out_noisy, "hidden_states", None)
    if hn is None or out_noisy.loss is None:
        return None

    hc_t = slice_states(hc, offset, width)
    hn_t = slice_states(hn, offset, width)
    if hc_t.shape[1] == 0:
        return None
    term = consistency_loss(hc_t, hn_t, cfg.eps)

    out_noisy.loss = out_noisy.loss + cfg.lam * term
    stats["cons_calls"] = stats.get("cons_calls", 0) + 1
    stats["cons_last"] = float(term.detach())
    return out_noisy
