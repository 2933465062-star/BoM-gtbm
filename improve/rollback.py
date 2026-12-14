"""M3: training-free 回滚推演 (rollback rollout).

思路
----
自回归世界模型在长序列上会"越走越歪"：某一帧一旦采到坏 token，后面的帧全被拖下水。
M3 不改权重、不重训，只在推理时逐帧生成，并给每一帧做一次"体检"：

    体检指标 = 该帧 256 个 token 的平均 top-1 概率 / 单个 token 重复占比

若低于阈值（说明模型对这一帧没把握 / 已崩成一团），就回滚掉这一帧、保留之前的上下文，
换个随机种子重采这一帧（最多 retries 次），取体检分数最高的一次续下去。

代价是生成调用次数变多（每帧 1~1+retries 次），因此报告结果时必须同时给出耗时。
"""

import torch
from dataclasses import dataclass, field


@dataclass
class RollbackConfig:
    n_frames: int = 16          # 要生成的帧数
    tokens_per_frame: int = 256  # 每帧 token 数（64x64 -> 16x16=256）
    tau: float = 0.35           # 帧置信度下限（平均 top-1 概率）
    dup_thr: float = 0.10       # 单 token id 在同一帧内的最大占比
    retries: int = 2            # 单帧最多额外重采几次
    temperature: float = 1.0
    top_k: int = 100
    pad_token_id: int = 50256


def _frame_health(scores, new_tokens, tokens_per_frame):
    """scores: tuple of [B, V] logits, new_tokens: [B, tpf]"""
    probs = [torch.softmax(s.float(), dim=-1) for s in scores]
    top1 = torch.stack([p.max(dim=-1).values for p in probs], dim=1)   # [B, tpf]
    mean_p = top1.mean(dim=1)                                          # [B]
    dup = []
    for b in range(new_tokens.shape[0]):
        ids = new_tokens[b].tolist()
        cnt = {}
        for t in ids:
            cnt[t] = cnt.get(t, 0) + 1
        dup.append(max(cnt.values()) / float(len(ids)))
    dup = torch.tensor(dup, device=new_tokens.device, dtype=torch.float32)
    return mean_p, dup


@torch.no_grad()
def rollback_generate(model, input_ids, cfg: RollbackConfig = None, gen_kwargs=None):
    """逐帧生成 + 坏帧回滚重采。

    input_ids: [B, L] 已含 context 帧
    返回 (seq [B, L+n_frames*tpf], stats dict)
    """
    cfg = cfg or RollbackConfig()
    gen_kwargs = dict(gen_kwargs or {})
    tpf = cfg.tokens_per_frame
    seq = input_ids
    stats = {"frames": cfg.n_frames, "retried": 0, "accepted_first": 0,
             "mean_conf": 0.0, "gen_calls": 0}
    conf_sum = 0.0

    for f in range(cfg.n_frames):
        best = None  # (score, tokens, conf)
        for attempt in range(cfg.retries + 1):
            attn = torch.ones_like(seq)
            out = model.generate(
                seq,
                attention_mask=attn,
                do_sample=True,
                temperature=cfg.temperature,
                top_k=cfg.top_k,
                max_new_tokens=tpf,
                output_scores=True,
                return_dict_in_generate=True,
                pad_token_id=cfg.pad_token_id,
                **gen_kwargs,
            )
            stats["gen_calls"] += 1
            new = out.sequences[:, seq.shape[1]:]
            mean_p, dup = _frame_health(out.scores, new, tpf)
            conf = float(mean_p.mean().item())
            score = conf - (dup.mean().item() if dup.mean().item() > cfg.dup_thr else 0.0)
            ok = (conf >= cfg.tau) and (dup.mean().item() <= cfg.dup_thr)
            if best is None or score > best[0]:
                best = (score, new, conf, ok)
            if ok:
                if attempt == 0:
                    stats["accepted_first"] += 1
                else:
                    stats["retried"] += 1
                break
            if attempt == cfg.retries:
                stats["retried"] += 1
        seq = torch.cat([seq, best[1]], dim=1)
        conf_sum += best[2]

    stats["mean_conf"] = conf_sum / max(1, cfg.n_frames)
    return seq, stats
