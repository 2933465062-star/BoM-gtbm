"""启动器：把改进接到原始 train_gpt 上，不改动它一行代码。

用法（在仓库根目录、激活 ivg 环境后）：

    set PYTHONPATH=C:\\SCI\\iVideoGPT
    python -m improve.launch --shr_p_max 0.75 --shr_k_max 8 ^
        --exp_name shr-bair --output_dir outputs/shr ^
        --pretrained_model_name_or_path <tokenizer 目录> ^
        --pretrained_transformer_path <transformer 目录> ^
        ...（其余参数和你平时训练完全一样）

原理：
    1) 只用 argparse 吃掉以 --shr_ 开头的自有参数，其余原样留给 train_gpt；
    2) 在 AutoModelForCausalLM.from_config 上加一层包装，模型一被创建
       就挂上 rollout 钩子（只改实例的 forward，不加子模块，
       所以 load_state_dict(strict=True) 不受影响）。
"""

import argparse
import sys

from .consistency import ConsistencyConfig
from .rollout import RolloutConfig, install, stats_line
from .schedule import Curriculum


def _scan(argv, name, default, cast=str):
    """在剩余参数里读一个值（支持 --x v 与 --x=v 两种写法）。"""
    for i, a in enumerate(argv):
        if a == name and i + 1 < len(argv):
            return cast(argv[i + 1])
        if a.startswith(name + "="):
            return cast(a.split("=", 1)[1])
    return default


def make_ctx_len(own, rest):
    if own.shr_ctx_tokens > 0:
        return own.shr_ctx_tokens
    context_length = _scan(rest, "--context_length", 2, int)
    # 与 CompressiveVQModel.tokenize 一致：每个上下文帧 1 个 scf + 16*16 个码，
    # 整个前缀的第一个 token 被丢弃 -> 257*context_length - 1
    return 257 * context_length - 1


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--shr_p_max", type=float, default=0.75)
    ap.add_argument("--shr_k_min", type=int, default=2)
    ap.add_argument("--shr_k_max", type=int, default=8)
    ap.add_argument("--shr_warmup", type=int, default=200)
    ap.add_argument("--shr_ramp", type=int, default=400)
    ap.add_argument("--shr_ctx_tokens", type=int, default=-1)
    ap.add_argument("--shr_frame_tokens", type=int, default=17)
    ap.add_argument("--shr_verbose", type=int, default=1)
    ap.add_argument("--shr_seed", type=int, default=0)
    # 方案2：一致性项
    ap.add_argument("--shr_lam", type=float, default=0.0)
    ap.add_argument("--shr_cons_every", type=int, default=2)
    ap.add_argument("--shr_cons_frames", type=int, default=4)
    # M2：置信度门控
    ap.add_argument("--shr_trust", type=int, default=0)
    ap.add_argument("--shr_trust_tau", type=float, default=0.55)
    # Step Forcing：锚定 + 单步自前向
    ap.add_argument("--shr_sf", type=int, default=0)
    ap.add_argument("--shr_sf_anchor", type=float, default=0.5)
    ap.add_argument("--shr_sf_sample", type=int, default=0)
    ap.add_argument("--shr_sf_temp", type=float, default=1.0)
    ap.add_argument("--shr_sf_topk", type=int, default=100)
    own, rest = ap.parse_known_args()

    # 原样交还给 train_gpt.parse_args()
    sys.argv = [sys.argv[0]] + rest

    import train_gpt as T

    act_cond = _scan(rest, "--action_conditioned", "0") in ("1", "True", "true")

    ctx = make_ctx_len(own, rest)
    cur = Curriculum(p_max=own.shr_p_max, k_min=own.shr_k_min, k_max=own.shr_k_max,
                     warmup_steps=own.shr_warmup, ramp_steps=own.shr_ramp,
                     seed=own.shr_seed)
    cfg = RolloutConfig(ctx_len=ctx, tokens_per_frame=own.shr_frame_tokens,
                        verbose=bool(own.shr_verbose),
                        trust=bool(own.shr_trust),
                        trust_tau=own.shr_trust_tau,
                        cons=ConsistencyConfig(lam=own.shr_lam,
                                               every=own.shr_cons_every,
                                               frames=own.shr_cons_frames),
                        sf=bool(own.shr_sf),
                        sf_anchor=own.shr_sf_anchor,
                        sf_sample=bool(own.shr_sf_sample),
                        sf_temp=own.shr_sf_temp,
                        sf_topk=own.shr_sf_topk)

    _orig_from_config = T.AutoModelForCausalLM.from_config.__func__

    def patched_from_config(cls, *a, **k):
        m = _orig_from_config(cls, *a, **k)
        return install(m, cfg, cur)

    T.AutoModelForCausalLM.from_config = classmethod(patched_from_config)

    print(f"[SHRT] 课程：warmup {own.shr_warmup} 步 p=0，随后 {own.shr_ramp} 步升到 "
          f"p={own.shr_p_max}、K={own.shr_k_min}->{own.shr_k_max}；上下文 {ctx} token，"
          f"每帧 {own.shr_frame_tokens} token；一致性 λ={own.shr_lam}"
          f"（每 {own.shr_cons_every} 次掺入、对齐污染段之后 {own.shr_cons_frames} 帧）")
    print(f"[SHRT] 模型模式：{'带动作 act-cond' if act_cond else '无动作 act-free'}"
          f"（带动作时会按模型自身的结构参数自动校正 ctx/帧长）")

    try:
        T.start_train()
    finally:
        print(stats_line(cfg))


if __name__ == "__main__":
    main()
