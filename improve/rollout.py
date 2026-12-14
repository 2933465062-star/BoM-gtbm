"""核心：把"模型自己生成的历史"掺进训练序列（方案1 + 可选一致性项）。

支持两种模型：
    - act-free（原版 HeadModel）：generate 是 transform 自带的那套，直接调用；
    - act-cond（HeadModelWithAction）：它的 generate 只能一次生成整段未来，
      且必须喂动作，所以这里自己实现"逐帧生成"，只生成前 K 帧。

不做的事（有意为之）：
    - 不修改仓库任何文件，不新增子模块，state_dict 的键完全不变；
    - 不改推理路径，推理时的 generate 保持原样；
    - 不接 straight-through 梯度（那段自回归太贵，见 README）。

做法：
    每次前向，按课程表决定是否掺入；
    若掺入，先用当前权重自回归生成 K 帧（no_grad、greedy，与评测解码一致），
    把这段生成出来的 token 覆盖到原序列对应的位置上，
    序列长度不变、labels 不变，损失仍算在真实的下一帧上。

    若打开一致性项（cons.lam > 0），再多做一次"干净历史"的 no_grad 前向，
    在污染段之后的若干帧的隐状态上对齐两路（见 consistency.py）。
"""

from dataclasses import dataclass, field
from typing import Tuple

import torch

from .consistency import ConsistencyConfig, consistency_loss, invoke as cons_invoke, slice_states


@dataclass
class RolloutConfig:
    ctx_len: int                    # 上下文 token 数 = (256+1)*context_length - 1
    tokens_per_frame: int = 17      # 每个未来帧：1 个 sdf + 16 个动态码
    pad_token_id: int = 50256
    verbose: bool = True
    cons: ConsistencyConfig = field(default_factory=ConsistencyConfig)
    stats: dict = field(default_factory=dict)
    # M2：置信度门控（对掺入段的低置信帧屏蔽监督）
    trust: bool = False
    trust_tau: float = 0.55
    # 带动作模型的补充信息（由 install 自动探测填入）
    act_cond: bool = False
    context_length: int = 1
    segment_length: int = 16
    action_dim: int = 0
    prelude: int = -1
    # Step Forcing：只自前向一帧 + 锚定比例 + 梯度截断（离散 token 下自动成立）
    sf: bool = False
    sf_anchor: float = 0.5          # 这批样本里有多大比例走"纯真值"（锚定）
    sf_sample: bool = False         # 自前向用采样解码（与推理口径对齐），否则贪心
    sf_temp: float = 1.0
    sf_topk: int = 100
    sf_stats: dict = field(default_factory=dict)


def split_sequence(input_ids: torch.Tensor, ctx_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """切成 [上下文, 未来]。"""
    assert input_ids.shape[1] > ctx_len, "序列长度必须大于上下文长度"
    return input_ids[:, :ctx_len], input_ids[:, ctx_len:]


def mix_future(ctx: torch.Tensor, gen: torch.Tensor, fut: torch.Tensor, n: int) -> torch.Tensor:
    """用生成的 n 个 token 替换未来的前 n 个，长度保持不变。"""
    assert n <= fut.shape[1], f"生成长度 {n} 超过未来长度 {fut.shape[1]}"
    if n == 0:
        return torch.cat([ctx, fut], dim=1)
    return torch.cat([ctx, gen[:, :n], fut[:, n:]], dim=1)


def _extract_ids(args, kwargs):
    if "input_ids" in kwargs:
        return kwargs["input_ids"], "kw"
    if len(args) > 0 and torch.is_tensor(args[0]):
        return args[0], "pos"
    return None, None


def detect_act_cond(model, cfg: RolloutConfig) -> RolloutConfig:
    """如果是 HeadModelWithAction，把它的结构参数抄进 cfg。"""
    if hasattr(model, "action_linear") and hasattr(model, "prelude_tokens_num"):
        cfg.act_cond = True
        cfg.prelude = int(model.prelude_tokens_num)
        cfg.context_length = int(model.context)
        cfg.segment_length = int(model.segment_length)
        cfg.action_dim = int(model.action_dim)
        cfg.tokens_per_frame = int(model.tokens_num_per_dyna) + 1
        if cfg.ctx_len <= 0:
            cfg.ctx_len = 257 * cfg.context_length - 1
    return cfg


def max_frames(cfg: RolloutConfig) -> int:
    """未来有多少帧可被污染（= segment_length - context）。"""
    return max(1, cfg.segment_length - cfg.context_length)


def gen_frames_act_cond(model, ctx_ids: torch.Tensor, action: torch.Tensor, k: int,
                        pad_token_id: int) -> torch.Tensor:
    """带动作模型：逐帧生成 k 帧（每帧 1 个 sdf + N 个动态码）。

    HeadModelWithAction.generate 只能一次生成整段，这里按它的注入规则
    （第 j 帧的 sdf 位置 += action[context-1+j]）逐帧复刻，只跑 k 次。
    """
    with torch.no_grad():
        device = ctx_ids.device
        # 与官方 generate 完全一致：先把未来第一帧的 sdf 拼上（它本身就是输入的一部分），
        # 每轮生成 16 个动态码、再补一个 sdf，循环 k 轮，最后丢掉尾部的 sdf。
        sdf = torch.full((ctx_ids.shape[0], 1), model.token_for_sdf,
                         dtype=ctx_ids.dtype, device=device)
        tokens = torch.cat([ctx_ids, sdf], dim=1)
        embeds = model.get_input_embeddings(tokens)
        act_emb = model.action_linear(action)
        for j in range(k):
            pos = model.prelude_tokens_num + j * (model.tokens_num_per_dyna + 1)
            if pos < embeds.shape[1]:
                embeds[:, pos, :] = embeds[:, pos, :] + act_emb[:, model.context - 1 + j, :]
            new = model.llm.generate(
                inputs_embeds=embeds,
                do_sample=False,
                pad_token_id=pad_token_id,
                max_new_tokens=model.tokens_num_per_dyna,
                use_cache=True,
            )
            step = torch.cat([new, sdf], dim=1)
            embeds = torch.cat([embeds, model.get_input_embeddings(step)], dim=1)
            tokens = torch.cat([tokens, step], dim=1)
        # tokens = [ctx(513), sdf, 16, sdf, 16, ...]；切掉开头 ctx 和尾部 sdf
        return tokens[:, model.prelude_tokens_num:-1]


def _embed_tokens(model, llm, tokens: torch.Tensor) -> torch.Tensor:
    """兼容三种形态：HeadModel.apply 风格、Llama 的 get_input_embeddings()、裸 embedding 层。"""
    f = getattr(model, "get_input_embeddings", None)
    if callable(f):
        try:
            out = f(tokens)
            if torch.is_tensor(out):
                return out
        except TypeError:
            pass
    g = getattr(llm, "get_input_embeddings", None)
    if callable(g):
        try:
            layer = g()
            if callable(layer):
                return layer(tokens)
        except TypeError:
            pass
    for obj, name in ((model, "emb"), (model, "embed_tokens"), (llm, "emb"),
                      (llm, "embed_tokens"), (getattr(llm, "model", None), "embed_tokens")):
        layer = getattr(obj, name, None) if obj is not None else None
        if callable(layer):
            return layer(tokens)
    raise AttributeError("找不到词嵌入层（model/llm 都没有 embed_tokens）")


def gen_one_frame(model, prefix_ids: torch.Tensor, action, s: int,
                  pad_token_id: int, act_cond: bool, cfg=None) -> torch.Tensor:
    """只生成第 s 帧（1 个 sdf + N 个动态码），前缀全部是真值。

    Step Forcing 的核心：只往前走一步，误差不会被摊到整段上。
    返回 [B, tokens_per_frame]，与序列中该帧的位置一一对应。
    """
    with torch.no_grad():
        device = prefix_ids.device
        # 钩子可能挂在 HeadModel 上，也可能挂在内部的 LlamaForCausalLM 上，
        # 两种情况都要能取到：帧长 / sdf token / 前缀长度 / 上下文长度。
        llm = getattr(model, "llm", model)
        fps = int(getattr(cfg, "tokens_per_frame", 17)) if cfg is not None else 17
        n_dyn = int(getattr(model, "tokens_num_per_dyna", fps - 1))
        sdf_attr = getattr(model, "token_for_sdf", None)
        if sdf_attr is None:
            conf = getattr(llm, "config", None)
            sdf_attr = (conf.vocab_size - 1) if conf is not None else 16385
        sdf_id = int(sdf_attr)
        prelude = int(getattr(model, "prelude_tokens_num", 0))
        ctx_n = int(getattr(model, "context", getattr(cfg, "context_length", 1)))
        sdf = torch.full((prefix_ids.shape[0], 1), sdf_id,
                         dtype=prefix_ids.dtype, device=device)
        tokens = torch.cat([prefix_ids, sdf], dim=1)
        embeds = _embed_tokens(model, llm, tokens)
        if act_cond:
            pos = prelude + s * (n_dyn + 1)
            if pos < embeds.shape[1]:
                act_emb = model.action_linear(action)
                embeds[:, pos, :] = embeds[:, pos, :] + act_emb[:, ctx_n - 1 + s, :]
        gen_kw = dict(inputs_embeds=embeds, pad_token_id=pad_token_id,
                      max_new_tokens=n_dyn, use_cache=True, do_sample=False)
        if cfg is not None and getattr(cfg, "sf_sample", False):
            gen_kw.update(do_sample=True, temperature=float(getattr(cfg, "sf_temp", 1.0)),
                          top_k=int(getattr(cfg, "sf_topk", 100)))
        new = llm.generate(**gen_kw)
        return torch.cat([sdf, new], dim=1)          # [B, 1 + n_dyn]


def step_forcing_forward(model, cfg: RolloutConfig, input_ids: torch.Tensor,
                         labels: torch.Tensor, action, orig_forward, args, kwargs, log=print):
    """锚定式单步自前向：一半样本用真值上下文，另一半在随机一帧上换成自己的预测。

    与 SHR（全序列自采样）的差别只在两点：
        - 只污染"一帧"，不是 K 帧（误差没有滚动累积的通道）；
        - 按样本锚定，整批里始终有一半是纯真值（模型不能靠"抄"取得全局最优）。
    梯度：生成在 no_grad 下完成、换回的是离散 token id，天然没有 BPTT，
    等价于 Step Forcing 的 stop-grad。
    """
    b = input_ids.shape[0]
    ctx_len = cfg.ctx_len
    f = cfg.tokens_per_frame
    n_frames = (input_ids.shape[1] - ctx_len) // f
    if n_frames < 1:
        cfg.sf_stats["skipped"] = cfg.sf_stats.get("skipped", 0) + 1
        return orig_forward(*args, **kwargs)

    # 锚定：这批里保留 sf_anchor 比例的样本为纯真值
    mask = torch.rand(b, device=input_ids.device) < (1.0 - cfg.sf_anchor)
    if mask.sum().item() == 0:
        cfg.sf_stats["skipped"] = cfg.sf_stats.get("skipped", 0) + 1
        return orig_forward(*args, **kwargs)

    # 随机选一帧污染（每批一个帧位，保证同一批内位置一致，便于拼批）
    s = int(torch.randint(0, n_frames, (1,)).item())
    start = ctx_len + s * f
    prefix = input_ids[:, :start]

    was_training = model.training
    model._shr_in_generate = True
    model.eval()
    try:
        gen = gen_one_frame(model, prefix, action, s, cfg.pad_token_id, cfg.act_cond, cfg)
    finally:
        model.train(was_training)
        model._shr_in_generate = False
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if gen.shape[1] != f:                 # 生成提前遇到 eos 的兜底
        cfg.sf_stats["short"] = cfg.sf_stats.get("short", 0) + 1
        return orig_forward(*args, **kwargs)

    mixed = input_ids.clone()
    rows = mask.nonzero(as_tuple=False).squeeze(-1)
    for r in rows.tolist():
        mixed[r, start:start + f] = gen[r, :f]

    cfg.sf_stats["calls"] = cfg.sf_stats.get("calls", 0) + 1
    cfg.sf_stats["rows"] = cfg.sf_stats.get("rows", 0) + int(mask.sum().item())
    cfg.sf_stats["tokens"] = cfg.sf_stats.get("tokens", 0) + int(mask.sum().item()) * f
    if cfg.verbose and cfg.sf_stats["calls"] % 100 == 0:
        log(f"[SF] 已单步自前向 {cfg.sf_stats['calls']} 次，累计 {cfg.sf_stats['rows']} 行，"
            f"最近污染帧 s={s}（共 {n_frames} 帧）")

    # 回填：input_ids 已在序列里换好，其它参数（labels/action）原样传
    kw = dict(kwargs)
    if "input_ids" in kw:
        kw["input_ids"] = mixed
        return orig_forward(*args, **kw)
    rest = args[1:] if len(args) > 1 else ()
    if rest:
        return orig_forward(mixed, *rest, **kw)
    if "labels" not in kw and labels is not None:
        kw["labels"] = labels
    return orig_forward(mixed, **kw)


def act_cond_hidden(model, tokens: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
    """复刻 HeadModelWithAction.forward 的动作注入，只取最后一层隐状态。

    仅用于一致性项：模型自身的 forward 不返回隐状态（除非开 reward/action_recon），
    所以这里自己拼一次输入嵌入，借 llm(..., output_hidden_states=True) 取出来。
    """
    inputs_embeds = model.get_input_embeddings(tokens)
    act_emb = model.action_linear(action)[:, model.context - 1:-1, :]
    idx = model.prelude_tokens_num + torch.arange(
        model.segment_length - model.context, device=tokens.device) * (model.tokens_num_per_dyna + 1)
    new_embeds = inputs_embeds.clone()
    new_embeds[:, idx, :] = new_embeds[:, idx, :] + act_emb
    out = model.llm(input_ids=None, inputs_embeds=new_embeds,
                   output_hidden_states=True, use_cache=False)
    return out.hidden_states[-1]


def install(model, cfg: RolloutConfig, curriculum, log=print):
    """给 model 实例挂上 rollout 训练钩子；返回 model 本身。

    只改实例属性 model.forward，不新增子模块，
    因此后续 model.load_state_dict(..., strict=True) 依然成立。
    """
    if getattr(model, "_shr_installed", False):
        return model

    detect_act_cond(model, cfg)

    orig_forward = model.forward
    cfg.stats.update(applied=0, skipped=0, generated_frames=0)

    if cfg.act_cond:
        # 带动作模型的 forward 不吐隐状态，这里在 llm 上加一个开关：
        # 只有一致性项要用的那一次前向才强制 output_hidden_states=True，
        # 生成（_shr_in_generate）期间一律不强制，省显存。
        _orig_llm_forward = model.llm.forward

        def _llm_forward(*a, **k):
            if (getattr(model, "_shr_force_hidden", False)
                    and not getattr(model, "_shr_in_generate", False)):
                k["output_hidden_states"] = True
            return _orig_llm_forward(*a, **k)

        model.llm.forward = _llm_forward
        model._shr_force_hidden = False

    def forward_with_rollout(*args, **kwargs):
        # 防止 generate 内部再次触发本钩子（否则递归）
        if getattr(model, "_shr_in_generate", False):
            return orig_forward(*args, **kwargs)
        # 只在训练态生效，评测一律走原路径
        if not model.training:
            return orig_forward(*args, **kwargs)

        input_ids, where = _extract_ids(args, kwargs)
        labels = kwargs.get("labels", args[1] if len(args) > 1 else None)
        if input_ids is None or labels is None:
            return orig_forward(*args, **kwargs)

        action = kwargs.get("action")
        if cfg.act_cond and action is None:
            cfg.stats["skipped"] += 1
            return orig_forward(*args, **kwargs)

        # ---- Step Forcing 路径（锚定 + 单步，与 SHR 全序列自采样互斥）----
        if cfg.sf:
            return step_forcing_forward(model, cfg, input_ids, labels, action,
                                        orig_forward, args, kwargs,
                                        log=log if cfg.verbose else (lambda *_: None))

        apply, k = curriculum.decide()
        k = min(k, max_frames(cfg))
        n = k * cfg.tokens_per_frame
        if not apply or n <= 0 or input_ids.shape[1] < cfg.ctx_len + n:
            cfg.stats["skipped"] += 1
            return orig_forward(*args, **kwargs)

        ctx, fut = split_sequence(input_ids, cfg.ctx_len)

        # ---- 生成：no_grad + eval + 递归守卫 ------------------------
        was_training = model.training
        model._shr_in_generate = True
        model.eval()
        try:
            with torch.no_grad():
                if cfg.act_cond:
                    gen = gen_frames_act_cond(model, ctx, action, k, cfg.pad_token_id)
                    conf = None
                elif cfg.trust:
                    full_out = model.generate(
                        ctx,
                        max_new_tokens=n,
                        do_sample=False,
                        use_cache=True,
                        attention_mask=torch.ones_like(ctx),
                        pad_token_id=cfg.pad_token_id,
                        output_scores=True,
                        return_dict_in_generate=True,
                    )
                    gen = full_out.sequences[:, ctx.shape[1]:]
                    conf = torch.stack(
                        [s.float().softmax(-1).max(-1).values for s in full_out.scores], dim=1
                    )
                else:
                    full = model.generate(
                        ctx,
                        max_new_tokens=n,
                        do_sample=False,
                        use_cache=True,
                        attention_mask=torch.ones_like(ctx),
                        pad_token_id=cfg.pad_token_id,
                    )
                    gen = full[:, ctx.shape[1]:]
                    conf = None
        finally:
            model.train(was_training)
            model._shr_in_generate = False
            # 自回归生成会占一大块临时显存（KV cache），训练激活还在，
            # 不主动归还的话后面评测/下一步容易触到 24G 上限（3090 上已实测过一次 OOM）
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if gen.shape[1] < n:  # 生成提前遇到 eos 的兜底
            n = gen.shape[1]
            if conf is not None:
                conf = conf[:, :n]
        if n <= 0:
            cfg.stats["skipped"] += 1
            return orig_forward(*args, **kwargs)

        mixed = mix_future(ctx, gen, fut, n)

        # ---- M2：置信度门控 ---------------------------------------
        gated_labels = None
        if cfg.trust and conf is not None and labels is not None:
            f = cfg.tokens_per_frame
            kk = max(1, n // f)
            span = kk * f
            conf_f = conf[:, :span].reshape(conf.shape[0], kk, f).mean(-1)
            low = conf_f < cfg.trust_tau
            drop = int(low.sum().item())
            cfg.stats["trust_dropped"] = cfg.stats.get("trust_dropped", 0) + drop
            cfg.stats["trust_total"] = cfg.stats.get("trust_total", 0) + int(low.numel())
            if drop > 0:
                gated_labels = labels.clone()
                keep = (~low).repeat_interleave(f, dim=1)
                seg = gated_labels[:, cfg.ctx_len:cfg.ctx_len + span]
                seg = torch.where(keep, seg, torch.full_like(seg, -100))
                gated_labels[:, cfg.ctx_len:cfg.ctx_len + span] = seg

        cfg.stats["applied"] += 1
        cfg.stats["generated_frames"] += k
        if cfg.verbose and cfg.stats["applied"] % 100 == 0:
            log(f"[SHRT] 已掺入 {cfg.stats['applied']} 次，累计生成 "
                f"{cfg.stats['generated_frames']} 帧，K={k}")

        # ---- 可选一致性项 -----------------------------------------
        do_cons = (cfg.cons.lam > 0 and where == "kw"
                   and cfg.stats["applied"] % max(1, cfg.cons.every) == 0)

        if do_cons and cfg.act_cond:
            # 带动作模型：干净路自己取一次隐状态（no_grad），
            # 掺入路走正常前向，隐状态靠 llm 的强制开关带出来。
            with torch.no_grad():
                hc = act_cond_hidden(model, input_ids, action)

            model._shr_force_hidden = True
            try:
                if where == "kw":
                    noisy_kwargs = dict(kwargs)
                    noisy_kwargs["input_ids"] = mixed
                    out = orig_forward(*args, **noisy_kwargs)
                else:
                    out = orig_forward(mixed, *args[1:], **kwargs)
            finally:
                model._shr_force_hidden = False

            hn = getattr(out, "hidden_states", None)
            if hn is None:
                cfg.stats["cons_skip_no_hidden"] = cfg.stats.get("cons_skip_no_hidden", 0) + 1
                return out
            hn = hn[-1]

            width = cfg.cons.frames * cfg.tokens_per_frame
            hc_t = slice_states((hc,), cfg.ctx_len + n, width)
            hn_t = slice_states((hn,), cfg.ctx_len + n, width)
            if hc_t.shape[1] > 0 and getattr(out, "loss", None) is not None:
                term = consistency_loss(hc_t, hn_t, cfg.cons.eps)
                out.loss = out.loss + cfg.cons.lam * term
                cfg.stats["cons_calls"] = cfg.stats.get("cons_calls", 0) + 1
                cfg.stats["cons_last"] = float(term.detach())
            return out

        if do_cons:
            out = cons_invoke(
                lambda *a, **k2: orig_forward(*a, **k2),
                args,
                dict(kwargs),
                mixed,
                cfg.cons,
                cfg.ctx_len + n,
                cfg.cons.frames * cfg.tokens_per_frame,
                cfg.stats,
                log=log if cfg.verbose else (lambda *_: None),
            )
            if out is not None:
                return out

        if where == "kw":
            kwargs = dict(kwargs)
            kwargs["input_ids"] = mixed
            if gated_labels is not None:
                kwargs["labels"] = gated_labels
            return orig_forward(*args, **kwargs)
        if gated_labels is not None and len(args) > 1:
            new_args = (mixed, gated_labels) + tuple(args[2:])
        else:
            new_args = (mixed,) + tuple(args[1:])
        return orig_forward(*new_args, **kwargs)

    model.forward = forward_with_rollout
    # 关键：让实例上的 forward 保留原方法的签名（transformers 的 generate 会按
    # forward 的签名决定是否把 attention_mask 等关键字参数传进来；用 *args/**kwargs
    # 包一层会让它认为模型不接受 attention_mask，导致 position_ids 为 None 而崩）
    try:
        import functools
        model.forward = functools.wraps(orig_forward)(forward_with_rollout)
    except Exception:
        pass
    model._shr_installed = True
    model._shr_cfg = cfg

    if cfg.verbose:
        mode = "带动作(act-cond)" if cfg.act_cond else "无动作(act-free)"
        log(f"[SHRT] 已挂载：{mode}，ctx_len={cfg.ctx_len}，每帧 {cfg.tokens_per_frame} token，"
            f"可污染帧数上限 {max_frames(cfg)}，一致性 λ={cfg.cons.lam}"
            f"（每 {cfg.cons.every} 次掺入、对齐污染段之后 {cfg.cons.frames} 帧）")
    return model


def stats_line(cfg: RolloutConfig) -> str:
    s = cfg.stats
    tot = s.get("applied", 0) + s.get("skipped", 0)
    if tot == 0:
        return "[SHRT] 尚未运行"
    base = (f"[SHRT] 前向 {tot} 次，掺入 {s['applied']} 次 "
            f"({100.0 * s['applied'] / tot:.1f}%)，累计生成 {s['generated_frames']} 帧")
    if s.get("cons_calls"):
        base += f"，一致性 {s['cons_calls']} 次（最近值 {s.get('cons_last', 0):.4f}）"
    return base
