"""机械自检：不需要数据、不需要权重、不需要 GPU。

覆盖：
    1) 序列切分/混合后长度不变、语义位置正确；
    2) 课程表单调、warmup 期恒为 p=0；
    3) 钩子在训练态生效、评测态绕过、generate 不递归、state_dict 键不变；
    4) 一致性项：λ=0 时与方案1完全一致；λ>0 时多一次干净前向、损失含一致性项、
       交替节流（every）生效。

运行：python improve/selftest.py
"""

import types

import torch
import torch.nn as nn

from improve.consistency import ConsistencyConfig, consistency_loss, slice_states
from improve.rollout import RolloutConfig, install, mix_future, split_sequence
from improve.schedule import Curriculum

CTX = 513
TPF = 17
FAKE_GEN = 9999


class DummyModel(nn.Module):
    """最小可用替身：有 generate、有 forward、能返回 hidden_states、可 strict 加载。"""

    def __init__(self):
        super().__init__()
        self.head = nn.Linear(4, 4)
        self.calls = []

    def generate(self, input_ids=None, max_new_tokens=0, **kw):
        b = input_ids.shape[0]
        new = torch.full((b, max_new_tokens), FAKE_GEN, dtype=input_ids.dtype)
        return torch.cat([input_ids, new], dim=1)

    def forward(self, input_ids=None, labels=None, output_hidden_states=False, **kw):
        self.calls.append((input_ids.clone(), labels is not None))
        # 隐状态 = 对"未来前两帧（也就是可被污染的那一段）"的 4 维摘要，
        # 这样只要历史被掺入，窗口内的隐状态就一定会变。
        span = input_ids[:, CTX:CTX + 2 * TPF].float()
        s = torch.stack([span.mean(1), span.max(1).values, span.min(1).values,
                         span.std(1) + 1e-3], dim=-1)
        h = s.unsqueeze(1).expand(-1, input_ids.shape[1], -1)
        loss = torch.zeros((), requires_grad=True) if labels is not None else None
        return types.SimpleNamespace(
            loss=loss,
            hidden_states=(h,) if output_hidden_states else None,
        )


def t_split_mix():
    ids = torch.arange(CTX + 17 * 16).view(1, -1)
    ctx, fut = split_sequence(ids, CTX)
    assert ctx.shape == (1, CTX) and fut.shape == (1, 272)
    gen = torch.full((1, 17 * 4), -1)
    mixed = mix_future(ctx, gen, fut, 17 * 4)
    assert mixed.shape == ids.shape, "混合后长度必须不变"
    assert torch.equal(mixed[:, :CTX], ctx)
    assert torch.equal(mixed[:, CTX:CTX + 68], gen)
    assert torch.equal(mixed[:, CTX + 68:], fut[:, 68:]), "后半段必须是真值"
    print("[ok] 切分/混合：长度不变，前 K 帧被替换，其余仍是真值")


def t_curriculum():
    cur = Curriculum(p_max=0.75, k_min=2, k_max=8, warmup_steps=100, ramp_steps=200)
    ps, ks = [], []
    for _ in range(400):
        cur.decide()
        ps.append(cur.current_p)
        ks.append(cur.current_k)
    assert ps[:100] == [0.0] * 100, "warmup 期必须 p=0"
    assert all(ps[i] <= ps[i + 1] + 1e-9 for i in range(len(ps) - 1)), "p 必须单调不减"
    assert all(ks[i] <= ks[i + 1] for i in range(len(ks) - 1)), "K 必须单调不减"
    assert abs(ps[-1] - 0.75) < 1e-9 and ks[-1] == 8, "退火终点必须到 p_max/k_max"
    print(f"[ok] 课程表：p 0->{ps[-1]:.2f}，K {ks[100]}->{ks[-1]}，warmup 严格为 0")


def t_install():
    m = DummyModel()
    m.train()
    cfg = RolloutConfig(ctx_len=CTX, tokens_per_frame=TPF, verbose=False)
    cur = Curriculum(p_max=1.0, k_min=4, k_max=4, warmup_steps=0, ramp_steps=1)
    install(m, cfg, cur, log=lambda *_: None)

    ids = torch.arange(CTX + 17 * 16).view(1, -1)
    labels = ids.clone()
    out = m(input_ids=ids, labels=labels)
    assert hasattr(out, "loss")
    assert len(m.calls) == 1, "λ=0 时内部只能有 1 次前向（generate 不得递归）"
    got = m.calls[0][0]
    assert got.shape == ids.shape, "送进模型的主序列长度必须不变"
    n = 4 * TPF
    assert torch.equal(got[:, :CTX], ids[:, :CTX])
    assert (got[:, CTX:CTX + n] == FAKE_GEN).all(), "K 帧必须来自生成"
    assert torch.equal(got[:, CTX + n:], ids[:, CTX + n:]), "其余必须保持真值"

    # 评测态必须绕过
    m.eval()
    m.calls.clear()
    m(input_ids=ids, labels=labels)
    assert torch.equal(m.calls[0][0], ids), "eval 模式不得掺入"

    # 挂载后 strict 加载仍然成立
    m2 = DummyModel()
    m2.load_state_dict(m.state_dict(), strict=True)
    print("[ok] 钩子：训练态掺入、eval 绕过、无递归、state_dict 键不变")


def t_consistency_math():
    h = torch.randn(2, 68, 8)
    assert consistency_loss(h, h.clone()).item() < 1e-6, "两路相同必须接近 0（float 误差内）"
    assert consistency_loss(h, h + 1.0).item() > 0.1, "两路不同必须 > 0"
    hs = (torch.zeros(2, 785, 8), torch.randn(2, 785, 8))
    t = slice_states(hs, 513 + 34, 4 * TPF)
    assert t.shape == (2, 68, 8), "必须精确切出污染段之后的 N 帧"
    print("[ok] 一致性数学：同路为 0、异路为正、窗口精确落在污染段之后")


def t_consistency_hook():
    m = DummyModel()
    m.train()
    cfg = RolloutConfig(ctx_len=CTX, tokens_per_frame=TPF, verbose=False,
                        cons=ConsistencyConfig(lam=1.0, every=1, frames=2))
    cur = Curriculum(p_max=1.0, k_min=2, k_max=2, warmup_steps=0, ramp_steps=1)
    install(m, cfg, cur, log=lambda *_: None)

    ids = torch.arange(CTX + 17 * 16).view(1, -1)
    out = m(input_ids=ids, labels=ids.clone())
    assert len(m.calls) == 2, "λ>0 且 every=1：必须先有一次干净前向，再一次掺入前向"
    clean, clean_has_labels = m.calls[0]
    noisy, noisy_has_labels = m.calls[1]
    assert torch.equal(clean, ids) and not clean_has_labels, "第一路必须是干净历史且不算损失"
    assert noisy.shape == ids.shape and noisy_has_labels, "第二路是掺入序列且要算损失"
    assert (noisy[:, CTX:CTX + 2 * TPF] == FAKE_GEN).all()
    assert out.loss.item() > 0, "总损失必须包含一致性项"
    assert cfg.stats["cons_calls"] == 1
    print("[ok] 一致性钩子：多一次干净前向、掺入前向不变、损失含一致性项")

    # 交替节流：every=2 时第 1 次掺入不做一致性
    m2 = DummyModel()
    m2.train()
    cfg2 = RolloutConfig(ctx_len=CTX, tokens_per_frame=TPF, verbose=False,
                         cons=ConsistencyConfig(lam=1.0, every=2, frames=2))
    cur2 = Curriculum(p_max=1.0, k_min=2, k_max=2, warmup_steps=0, ramp_steps=1)
    install(m2, cfg2, cur2, log=lambda *_: None)
    m2(input_ids=ids, labels=ids.clone())
    assert len(m2.calls) == 1, "every=2 的第 1 次掺入不应触发一致性"
    print("[ok] 一致性节流：every=2 时首次掺入单前向，成本可控")


def t_positional():
    m = DummyModel()
    m.train()
    cfg = RolloutConfig(ctx_len=CTX, tokens_per_frame=TPF, verbose=False)
    cur = Curriculum(p_max=1.0, k_min=2, k_max=2, warmup_steps=0, ramp_steps=1)
    install(m, cfg, cur, log=lambda *_: None)
    ids = torch.arange(CTX + 17 * 16).view(1, -1)
    m(ids, ids.clone())
    assert m.calls[0][0].shape == ids.shape
    print("[ok] 位置参数调用同样生效")


# ---------------- 带动作模型（act-cond）----------------

CTX2 = 513          # context_length=2
SEG = 12            # segment_length
FUT = SEG - 2       # 10 帧可污染
HID = 8


class FakeLLM(nn.Module):
    """只做两件事：generate 吐假 token；forward 吐隐状态。"""

    def __init__(self):
        super().__init__()
        self.gen_calls = 0
        self.emb = nn.Embedding(4096, HID)

    def generate(self, inputs_embeds=None, max_new_tokens=0, **kw):
        self.gen_calls += 1
        b = inputs_embeds.shape[0]
        return torch.full((b, max_new_tokens), FAKE_GEN, dtype=torch.long,
                          device=inputs_embeds.device)

    def forward(self, inputs_embeds=None, labels=None, output_hidden_states=False, **kw):
        h = inputs_embeds.clone()
        loss = torch.zeros((), requires_grad=True) if labels is not None else None
        return types.SimpleNamespace(
            loss=loss,
            hidden_states=(h,) if output_hidden_states else None,
        )


class DummyActCondModel(nn.Module):
    """模拟 HeadModelWithAction：结构参数同名，generate 必须喂动作。"""

    def __init__(self):
        super().__init__()
        self.prelude_tokens_num = CTX2
        self.context = 2
        self.segment_length = SEG
        self.tokens_num_per_dyna = 16
        self.token_for_sdf = 19999
        self.action_dim = 5
        self.emb = nn.Embedding(20000, HID)
        self.action_linear = nn.Linear(5, HID)
        self.llm = FakeLLM()
        self.calls = []

    def get_input_embeddings(self, ids):
        return self.emb(ids)

    def forward(self, input_ids=None, labels=None, action=None,
                output_hidden_states=False, **kw):
        self.calls.append((input_ids.clone(), labels is not None))
        embeds = self.get_input_embeddings(input_ids)
        act = self.action_linear(action)[:, self.context - 1:-1, :]
        idx = self.prelude_tokens_num + torch.arange(
            self.segment_length - self.context) * (self.tokens_num_per_dyna + 1)
        e = embeds.clone()
        e[:, idx, :] = e[:, idx, :] + act
        return self.llm(inputs_embeds=e, labels=labels,
                        output_hidden_states=output_hidden_states)


def t_act_cond_basic():
    m = DummyActCondModel()
    m.train()
    cfg = RolloutConfig(ctx_len=-1, tokens_per_frame=17, verbose=False)
    cur = Curriculum(p_max=1.0, k_min=3, k_max=3, warmup_steps=0, ramp_steps=1)
    install(m, cfg, cur, log=lambda *_: None)

    assert cfg.act_cond, "必须自动识别为带动作模型"
    assert cfg.ctx_len == CTX2, f"ctx_len 应自动校正为 {CTX2}，实际 {cfg.ctx_len}"
    assert cfg.tokens_per_frame == 17
    assert m._shr_cfg is cfg

    ids = torch.randint(0, 1000, (2, CTX2 + 17 * FUT))
    act = torch.randn(2, SEG, 5)
    out = m(input_ids=ids, labels=ids.clone(), action=act)
    assert hasattr(out, "loss")

    got, has_labels = m.calls[0]
    assert got.shape == ids.shape, "掺入后长度必须不变"
    n = 3 * 17
    seg = got[:, CTX2:CTX2 + n]
    assert int((seg[0] == 19999).sum()) == 3, "每帧开头必须是 sdf（与训练布局一致）"
    assert int((seg[0] == FAKE_GEN).sum()) == 3 * 16, "每帧 16 个动态码必须来自生成"
    assert torch.equal(got[:, CTX2 + n:], ids[:, CTX2 + n:]), "其余仍为真值"
    assert m.llm.gen_calls == 3, f"逐帧生成必须调 3 次，实际 {m.llm.gen_calls}"

    # 评测态绕过
    m.eval()
    m.calls.clear()
    m.llm.gen_calls = 0
    m(input_ids=ids, labels=ids.clone(), action=act)
    assert torch.equal(m.calls[0][0], ids), "eval 模式不得掺入"
    assert m.llm.gen_calls == 0, "eval 模式不得触发生成"
    print("[ok] 带动作模型：自动识别结构、逐帧生成 K 帧、长度不变、eval 绕过")


def t_act_cond_clamp():
    m = DummyActCondModel()
    m.train()
    cfg = RolloutConfig(ctx_len=-1, verbose=False)
    cur = Curriculum(p_max=1.0, k_min=20, k_max=20, warmup_steps=0, ramp_steps=1)
    install(m, cfg, cur, log=lambda *_: None)
    ids = torch.randint(0, 1000, (1, CTX2 + 17 * FUT))
    act = torch.randn(1, SEG, 5)
    m(input_ids=ids, labels=ids.clone(), action=act)
    assert m.llm.gen_calls == FUT, f"K 必须被夹到 {FUT} 帧，实际 {m.llm.gen_calls}"
    print(f"[ok] 带动作模型：K 超上限自动夹到 {FUT} 帧（未来帧总数）")


def t_act_cond_consistency():
    m = DummyActCondModel()
    m.train()
    cfg = RolloutConfig(ctx_len=-1, verbose=False,
                        cons=ConsistencyConfig(lam=1.0, every=1, frames=2))
    cur = Curriculum(p_max=1.0, k_min=2, k_max=2, warmup_steps=0, ramp_steps=1)
    install(m, cfg, cur, log=lambda *_: None)
    ids = torch.randint(0, 1000, (1, CTX2 + 17 * FUT))
    act = torch.randn(1, SEG, 5)
    out = m(input_ids=ids, labels=ids.clone(), action=act)
    assert cfg.stats["cons_calls"] == 1, "一致性必须触发一次"
    assert out.loss.item() > 0, "总损失必须包含一致性项"
    assert torch.isfinite(torch.tensor(cfg.stats["cons_last"]))
    print("[ok] 带动作模型一致性：隐状态取自 llm、损失含一致性项")


if __name__ == "__main__":
    torch.manual_seed(0)
    t_split_mix()
    t_curriculum()
    t_install()
    t_consistency_math()
    t_consistency_hook()
    t_positional()
    t_act_cond_basic()
    t_act_cond_clamp()
    t_act_cond_consistency()
    print("\n全部通过。")


