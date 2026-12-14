"""改进方案（SHRT: Self-History Rollout Training）代码包。

原则：不改动仓库原有任何文件。所有实现都在本目录内，
通过运行时给 model.forward 挂一个包装函数接入原始训练脚本。

文件：
    schedule.py  课程表（污染比例 p 与 rollout 深度 K 的退火）
    rollout.py   核心：序列切分、混合、以及给模型装钩子
    launch.py    启动器：解析自己的参数，把其余参数原样交给 train_gpt.start_train()
    selftest.py  不依赖数据与权重的机械自检
"""

from .schedule import Curriculum
from .rollout import install, mix_future, split_sequence

__all__ = ["Curriculum", "install", "mix_future", "split_sequence"]
