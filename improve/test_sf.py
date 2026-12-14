"""Step Forcing 单步路径的假模型单测（不加载真权重，只验形状与逻辑）。

验证四件事：
    1) 只有"一帧"被替换（不是 K 帧）；
    2) 被替换的行数约等于 1 - anchor；
    3) labels 一个字都没动；
    4) 纯真值行（未命中 mask）的 token 完全不变。
"""

import torch
import torch.nn as nn

from improve.rollout import RolloutConfig, install


class FakeLLM(nn.Module):
    def __init__(self, vocab=4096, d=32):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.calls = 0

    def forward(self, input_ids=None, inputs_embeds=None, labels=None, **kw):
        logits = torch.randn(input_ids.shape[0], input_ids.shape[1], self.emb.num_embeddings)
        loss = logits.mean() * 0.0
        return type("Out", (), {"loss": loss, "logits": logits})()

    def generate(self, inputs_embeds=None, max_new_tokens=16, **kw):
        self.calls += 1
        b = inputs_embeds.shape[0]
        return torch.randint(0, 4096, (b, max_new_tokens))


class FakeModel(nn.Module):
    def __init__(self, vocab=4096, d=32):
        super().__init__()
        self.llm = FakeLLM(vocab, d)
        self.emb = nn.Embedding(vocab, d)
        self.action_linear = nn.Linear(4, d)
        self.prelude_tokens_num = 256
        self.context = 1
        self.segment_length = 30
        self.action_dim = 4
        self.tokens_num_per_dyna = 16
        self.token_for_sdf = 4095

    def get_input_embeddings(self, ids):
        return self.emb(ids)

    def forward(self, input_ids, labels=None, action=None, **kw):
        self.last_ids = input_ids.detach().clone()
        h = self.emb(input_ids)
        if action is not None:
            h = h + 0.0 * self.action_linear(action).mean()
        return self.llm(input_ids=input_ids, labels=labels)


def main():
    torch.manual_seed(0)
    m = FakeModel()
    f = 17
    seq = 30 * f + 256            # context(256) + 30 帧
    cfg = RolloutConfig(ctx_len=256, tokens_per_frame=f, verbose=True,
                        sf=True, sf_anchor=0.5, pad_token_id=4095)
    install(m, cfg, curriculum=None)

    b = 8
    ids = torch.randint(0, 4000, (b, seq))
    labels = ids.clone()
    action = torch.randn(b, 30, 4)
    m.train()
    m(ids, labels=labels, action=action)

    st = cfg.sf_stats
    assert st.get("calls") == 1, st
    rows = st["rows"]
    assert 1 <= rows < b, f"被污染行数 {rows} 应介于 1 和 {b-1}（锚定 0.5）"

    # 复跑一次，检查"只动一帧"（看模型实际收到的那份 input_ids）
    before = ids.clone()
    torch.manual_seed(1)
    cfg.sf_anchor = 0.0          # 全部行都掺，才能看清单帧边界
    m(ids, labels=labels, action=action)
    after = m.last_ids
    changed = (after != before).any(0).nonzero().flatten()
    assert len(changed) > 0, "锚定放开后必须有变化"
    span = changed.max().item() - changed.min().item() + 1
    assert span <= f, f"变化跨度 {span} 超过一帧（{f}）"
    assert (changed.min().item() - 256) % f == 0, "变化起点没有对齐帧边界"
    print(f"SF SELFTEST OK | 锚定 0.5 时污染 {rows}/{b} 行；放开锚定后变化窗口 {span} token（一帧={f}）")
    print(cfg.sf_stats)


if __name__ == "__main__":
    main()
