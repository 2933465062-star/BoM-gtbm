"""课程表：训练时逐步把"自己的历史"掺进来。

前 warmup 步全程用真值历史（p=0，相当于普通微调，作为对照基线）；
随后 ramp 步内，p 从 0 线性升到 p_max，K（掺入的帧数）从 k_min 升到 k_max。

p_max 默认 0.75 而不是 1.0：
    始终保留 25% 的干净样本，防止模型退化成"只会救火"、
    单步精度掉下来。这条是硬约束，不要改满。
"""

import torch


class Curriculum:
    def __init__(self,
                 p_max: float = 0.75,
                 k_min: int = 2,
                 k_max: int = 8,
                 warmup_steps: int = 200,
                 ramp_steps: int = 400,
                 seed: int = 0):
        assert 0.0 <= p_max <= 1.0
        assert 1 <= k_min <= k_max
        self.p_max = p_max
        self.k_min = k_min
        self.k_max = k_max
        self.warmup_steps = warmup_steps
        self.ramp_steps = max(1, ramp_steps)
        self._gen = torch.Generator().manual_seed(seed)
        self.step = 0

    # ---- 只读属性 --------------------------------------------------
    @property
    def phase(self) -> str:
        if self.step < self.warmup_steps:
            return "warmup"
        if self.step < self.warmup_steps + self.ramp_steps:
            return "ramp"
        return "steady"

    @property
    def progress(self) -> float:
        if self.phase == "warmup":
            return 0.0
        if self.phase == "ramp":
            return (self.step - self.warmup_steps) / self.ramp_steps
        return 1.0

    @property
    def current_p(self) -> float:
        return self.p_max * self.progress

    @property
    def current_k(self) -> int:
        k = self.k_min + (self.k_max - self.k_min) * self.progress
        return int(round(k))

    # ---- 每步决策 --------------------------------------------------
    def decide(self):
        """返回 (是否掺入自生成历史, 掺入帧数K)。"""

        self.step += 1
        p = self.current_p
        if p <= 0.0:
            return False, 0
        if p >= 1.0:
            return True, self.current_k
        r = torch.rand(1, generator=self._gen).item()
        return (r < p), (self.current_k if r < p else 0)

    def state_dict(self):
        return dict(p_max=self.p_max, k_min=self.k_min, k_max=self.k_max,
                    warmup_steps=self.warmup_steps, ramp_steps=self.ramp_steps,
                    step=self.step)

    def __repr__(self):
        return (f"Curriculum(phase={self.phase}, p={self.current_p:.3f}, "
                f"K={self.current_k}, step={self.step})")
