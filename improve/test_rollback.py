import sys, types, torch
sys.path.insert(0, r"C:\SCI\iVideoGPT")
from improve.rollback import RollbackConfig, rollback_generate


class FakeOut:
    def __init__(self, sequences, scores):
        self.sequences = sequences
        self.scores = scores


class FakeModel:
    """每帧返回 tpf 个 token；当 flag 为 True 时故意造低置信度帧（均匀分布）。"""

    def __init__(self, tpf=256, bad_frame=3):
        self.tpf = tpf
        self.bad_frame = bad_frame
        self.calls = 0

    def generate(self, input_ids, attention_mask=None, max_new_tokens=256,
                 output_scores=True, return_dict_in_generate=True, **kw):
        self.calls += 1
        B, L = input_ids.shape
        frame_idx = (L - 1) // self.tpf
        # 前两次命中坏帧就用均匀分布（低置信），第三次修好
        bad = frame_idx in (2, 3)
        ids = torch.randint(0, 500, (B, max_new_tokens))
        if bad:
            scores = tuple(torch.zeros(B, 6000) for _ in range(max_new_tokens))
            ids[:] = ids[0, 0].item()  # 全重复，触发 dup 规则
        else:
            steps = []
            for t in range(max_new_tokens):
                logits = torch.full((B, 6000), -12.0)
                for b in range(B):
                    logits[b, ids[b, t]] = 12.0
                steps.append(logits)
            scores = tuple(steps)
        seq = torch.cat([input_ids, ids], dim=1)
        return FakeOut(seq, scores)


m = FakeModel()
cfg = RollbackConfig(n_frames=6, tokens_per_frame=256, tau=0.30, dup_thr=0.10, retries=2)
x = torch.arange(0, 512, dtype=torch.long).unsqueeze(0)
seq, st = rollback_generate(m, x, cfg)
print("len", seq.shape, "expect", 512 + 6 * 256)
print("stats", st)
assert seq.shape[1] == 512 + 6 * 256
assert st["retried"] >= 2, "应至少回滚一帧"
assert st["mean_conf"] > 0
print("ROLLBACK LOGIC OK")

