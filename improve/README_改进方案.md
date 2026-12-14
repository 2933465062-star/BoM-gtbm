# 改进方案（代码版）：SHRT — 让模型在训练时看自己生成的画面

这份代码对应之前定稿的算法。**原仓库一个字节都没动**：没有改 `train_gpt.py`，
没有改 `compressive_vq_model.py`，没有新增子模块、没有改 state_dict。
所有新东西都在 `improve/` 这个目录里。

> 方案2（一致性版）是在本目录基础上加的三个开关，说明见 `改进方案2_一致性版.md`。
> 本文件讲的是方案1（λ=0 时的行为），也就是方案2 里"只开一半"的那个配置。

---

## 一、改的到底是哪一处

只有一处，就是"训练时喂给模型的历史画面，从真值换成模型自己生成的"。

原来的训练：模型永远看数据集里的真值前几帧，所以它从来没见过"自己生成出来的、
带误差的画面"。到了推理，它必须看自己生成的画面，误差一帧帧滚起来 ——
这就是诊断里那个 `−4.08 dB` 的来源。

改进后：训练时按比例 p 抽一批样本，先用当前权重自己生成 K 帧
（greedy、no_grad，和评测解码完全一致），把这 K 帧的 token 覆盖到原序列对应的位置，
后面的真值帧和损失完全不动。

一句话：**训练时让它站在自己的错误上继续往下学，而不是站在标准答案上。**

---

## 二、为什么这样做不会崩

四条约束，都已写进代码并做了机械验证：

1. **序列长度不变**。生成段是"等长替换"，不是"插进去"。位置编码、attention mask、
   labels 全部对齐。
2. **损失只算在真值上**。被替换那段，labels 里仍是真实码，模型在自己生成的历史之后
   依然被真实下一帧监督 —— 这正是想要的信号。
3. **p 永远不到 1**（默认 0.75）。始终保留 25% 干净样本，防止"只会救火、单步变差"。
   这条是硬约束，别改成 1.0。
4. **推理路径完全没碰**。参数、延迟、显存、每帧 token 数一个都没变，
   这是结构性的，不是"测出来差不多"。

---

## 三、怎么跑

```bat
cd /d C:\SCI\iVideoGPT
set PYTHONPATH=C:\SCI\iVideoGPT
set TORCH_HOME=E:\torch_home

C:\Users\ayli\miniconda3\envs\ivg\python.exe -m improve.launch ^
  --exp_name shr-bair ^
  --output_dir outputs ^
  --shr_p_max 0.75 --shr_k_min 2 --shr_k_max 8 --shr_warmup 200 --shr_ramp 400 ^
  --pretrained_transformer_path pretrained_models\ivideogpt-bair-64-act-free\transformer ^
  --pretrained_model_name_or_path pretrained_models\ivideogpt-bair-64-act-free\tokenizer ^
  --context_length 2 --segment_length 16 ^
  （其余训练参数和你平时完全一样）
```

`--shr_` 开头的参数被启动器吃掉，其余参数原样交给原来的 `train_gpt.parse_args()`，
所以现在那条能跑通的命令，只要把开头的 `python train_gpt.py` 换成
`python -m improve.launch` 就能用。

开跑前先自检（不需要数据、不需要权重、不需要显卡，几秒）：

```bat
set PYTHONPATH=C:\SCI\iVideoGPT
C:\Users\ayli\miniconda3\envs\ivg\python.exe improve\selftest.py
```

---

## 四、参数与对照实验怎么配

| 参数 | 默认 | 含义 | 什么时候动 |
|---|---|---|---|
| `--shr_p_max` | 0.75 | 掺入比例上限 | **基线对照用 0**（等于普通微调，必须跑） |
| `--shr_k_min/k_max` | 2 / 8 | 掺入帧数范围 | 诊断显示失效在 2–6 帧内饱和，8 够用 |
| `--shr_warmup` | 200 | 前 N 步纯真值预热 | 显存/稳定性出问题时加大 |
| `--shr_ramp` | 400 | 升到 p_max 的步数 | 同上 |
| `--shr_lam` | 0.0 | 一致性项权重（方案2，0 即关闭） | 见 `改进方案2_一致性版.md` |
| `--shr_cons_every` | 2 | 每 N 次掺入做一次双前向 | 显存吃紧就调大 |
| `--shr_cons_frames` | 4 | 对齐污染段之后的帧数 | 一般不用动 |

三列对照（论文表里必须有）：

- 原版权重（不训练）
- `--shr_p_max 0`（同样步数微调、不掺入）→ 证明涨的不是"多训了几步"
- `--shr_p_max 0.75`（改进版）

---

## 五、这一版**没有**做的事（必须说清楚）

1. **直通梯度（straight-through）没接**。生成段是 `no_grad` 出来的硬码，梯度不会回传到
   "选码"那一步。原因很实在：要让梯度穿过 K 帧自回归，需要 17×K 次串行前向并保留计算图，
   单卡 3090 跑不动（训练时间翻十几倍）。**所以现在这版是"看自己的错"，
   还不是"从自己的错里学梯度"。** 论文若主张后者，得等第二阶段；
   若只主张前者，现在这版就是完整实现。
2. **只支持 action-free**。带 `--action_conditioned` 时启动器会打印提示并直接跳过挂载
   （`HeadModelWithAction` 的前向契约和损失结构不同，硬接会算错）。
3. **没做一致性项**（干净/自生成双前向的 KL）。留了位置，等主线跑通再加。

---

## 六、跑起来之后看什么

前 200 步（warmup）里看不到 `[SHRT] 已掺入 ...` 是正常的；
进入 ramp 后每 100 次掺入打一行日志，确认：

- 掺入比例是否真的接近 p（不是 0 也不是 100%）；
- 累计生成帧数是否随步数线性增长。

如果一直不涨，只有一个原因：`ctx_len` 和实际序列对不上，
用 `--shr_ctx_tokens` 手动指定（ctx=2 时是 513，ctx=1 时是 256）。

---

## 七、目录

```
improve/
  __init__.py     对外出口
  schedule.py     课程表（p 与 K 的退火，纯逻辑，可单测）
  rollout.py      切分 / 混合 / 钩子安装（核心）
  consistency.py  一致性项（方案2，默认关闭）
  launch.py       启动器（吃自己的参数，其余原样转交）
  selftest.py     机械自检（7 项）
```
