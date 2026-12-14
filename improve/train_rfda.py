"""独立 RFDA 训练入口。保留官方 train_gpt.py 不变。

A 机：python -m improve.train_rfda --lambda_i3d 0.001 --lambda_dino 0.001 ...
B 机：python -m improve.train_rfda --lambda_i3d 0.001 --lambda_dino 0 ...
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from accelerate import Accelerator
from accelerate.utils import set_seed
from safetensors.torch import load_file
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModelForCausalLM, get_scheduler

from .rfda import RFDAConfig, DifferentiableRollout, FDSpace, I3DFeatures, DinoFeatures


def args_parser():
    p = argparse.ArgumentParser()
    p.add_argument('--root', default='.')
    p.add_argument('--tokenizer_path', default='pretrained_models/ivideogpt-bair-64-act-free/tokenizer')
    p.add_argument('--transformer_path', required=True)
    p.add_argument('--config_path', default='configs/llama/config.json')
    p.add_argument('--output_dir', required=True)
    p.add_argument('--steps', type=int, default=5000)
    p.add_argument('--start_step', type=int, default=0)
    p.add_argument('--save_every', type=int, default=500)
    p.add_argument('--batch_size', type=int, default=2)
    p.add_argument('--micro_batch_size', type=int, default=1)
    p.add_argument('--lr', type=float, default=2e-5)
    p.add_argument('--min_lr', type=float, default=2e-6)
    p.add_argument('--warmup', type=int, default=100)
    p.add_argument('--num_workers', type=int, default=2)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--frames', type=int, default=16)
    p.add_argument('--lambda_i3d', type=float, default=0.001)
    p.add_argument('--lambda_dino', type=float, default=0.001)
    p.add_argument('--fd_every', type=int, default=1)
    p.add_argument('--ref_batches', type=int, default=16)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--resume', default='')
    return p.parse_args()


def main():
    args = args_parser()
    os.chdir(args.root)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'config.json').write_text(json.dumps(vars(args), indent=2), encoding='utf-8')
    set_seed(args.seed)
    device = torch.device('cuda')
    torch.backends.cuda.matmul.allow_tf32 = True

    # 从官方 dataloader 复用训练数据、增强与采样协议。
    import train_gpt as T
    sys_args = [
        '--oxe_data_mixes_type', 'bair', '--resolution', '64', '--segment_length', str(args.frames + 1),
        '--context_length', '1', '--per_device_train_batch_size', str(args.batch_size),
        '--config_name', args.config_path,
        '--per_device_eval_batch_size', '1', '--dataloader_num_workers', str(args.num_workers),
        '--vqgan_type', 'ctx_vqgan', '--pretrained_model_name_or_path', args.tokenizer_path,
    ]
    import sys
    old_argv = sys.argv
    sys.argv = [sys.argv[0]] + sys_args
    try:
        train_args = T.parse_args()
        train_loader, _ = T.get_dataloaders(train_args)
    finally:
        sys.argv = old_argv
    vq, vocab_size = T.get_tokenizer(train_args)
    vq.to(device).eval()
    for p in vq.parameters():
        p.requires_grad_(False)

    config = AutoConfig.from_pretrained(args.config_path)
    config.vocab_size = vocab_size
    model = AutoModelForCausalLM.from_config(config)
    state = load_file(str(Path(args.transformer_path) / 'model.safetensors'))
    model.load_state_dict(state, strict=True)
    model.to(device)
    # 16 帧自由 rollout 的最后一个前向必须保留梯度，checkpoint 会把激活重算出来。
    model.gradient_checkpointing_disable()
    model.config.use_cache = False
    # 关闭 dropout 只用于自由 rollout，CE 训练仍使用模型训练态。
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    total_steps = args.steps
    def lr_at(step):
        if step < args.warmup:
            return args.lr * (step + 1) / max(1, args.warmup)
        t = (step - args.warmup) / max(1, total_steps - args.warmup)
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * min(1, t)))
    start = args.start_step
    resumed_spaces = None
    if args.resume:
        ckpt = torch.load(args.resume, map_location='cpu')
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        start = int(ckpt['step'])
        resumed_spaces = ckpt.get('spaces')
        print(f'[RFDA] resumed from step {start}', flush=True)

    cfg = RFDAConfig(n_frames=args.frames, lambda_i3d=args.lambda_i3d,
                     lambda_dino=args.lambda_dino)
    i3d = I3DFeatures(cfg.i3d_path).to(device).eval() if cfg.lambda_i3d else None
    dino = DinoFeatures(cfg.dino_path).to(device).eval() if cfg.lambda_dino else None
    extractor = DifferentiableRollout(model, vq, cfg)

    # 先冻结真实数据统计量，真实侧协方差不做对角近似。
    ref_sum, ref_m2, ref_n = {}, {}, {}
    ref_i3d = [] if i3d is not None else None
    ref_dino = [] if dino is not None else None
    data_iter = iter(train_loader)
    def next_batch():
        nonlocal data_iter
        try:
            return next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            return next(data_iter)
    print(f'[RFDA] collecting reference: {args.ref_batches} batches', flush=True)
    for j in range(args.ref_batches):
        batch = next_batch().to(device)
        # 参考视频长度与生成长度一致，并保留真实首帧。
        with torch.no_grad():
            if i3d is not None:
                ref_i3d.append(i3d(batch).cpu())
            if dino is not None:
                ref_dino.append(dino(batch).cpu())
        if (j + 1) % 4 == 0:
            print(f'[RFDA] ref {j+1}/{args.ref_batches}', flush=True)
    spaces = {}
    if i3d is not None:
        f = torch.cat(ref_i3d).float()
        mu, m2 = f.mean(0), f.T @ f / f.shape[0]
        spaces['i3d'] = FDSpace('i3d', (mu, m2 - mu.outer(mu)), f.shape[1], device)
        del ref_i3d, f
    if dino is not None:
        f = torch.cat(ref_dino).float()
        mu, m2 = f.mean(0), f.T @ f / f.shape[0]
        spaces['dino'] = FDSpace('dino', (mu, m2 - mu.outer(mu)), f.shape[1], device)
        del ref_dino, f
    print('[RFDA] reference ready: ' + ','.join(f'{k}:{v.dim}' for k, v in spaces.items()), flush=True)
    if resumed_spaces:
        for k, st in resumed_spaces.items():
            if k in spaces:
                spaces[k].ema_mu.copy_(st['ema_mu'].to(device))
                spaces[k].ema_m2.copy_(st['ema_m2'].to(device))
                spaces[k].count = int(st['count'])
        print('[RFDA] EMA statistics restored', flush=True)

    def save(step):
        path = out / f'checkpoint_{step:06d}'
        path.mkdir(exist_ok=True)
        model.save_pretrained(path, safe_serialization=True)
        torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'step': step,
                    'spaces': {k: v.state_dict() for k, v in spaces.items()}}, out / 'trainer_state.pt')
        print(f'[RFDA] saved {step}', flush=True)

    t0 = time.time()
    model.train()
    step = start
    # 让早期评测有真实可加载的 checkpoint，0 步即未训练基线。
    save(start)
    while step < total_steps:
        pixel = next_batch().to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        ce_total = 0.0
        n_micro = pixel.shape[0]
        # 微批串行生成；先缓存特征，再按整个 batch 求统计并反向，避免复制样本造协方差。
        vals = {'ce': 0.0, 'i3d_fd': 0.0, 'dino_fd': 0.0}
        generated_features = {k: [] for k in spaces}
        for micro in range(n_micro):
            single = pixel[micro:micro+1]
            # CE 使用官方完整教师强制路径。
            with torch.no_grad():
                ids, labels = vq.tokenize(single, 1)
            out_ce = model(input_ids=ids, labels=labels, use_cache=False)
            (out_ce.loss / n_micro).backward()
            vals['ce'] += float(out_ce.loss.detach()) / n_micro
            if cfg.lambda_i3d or cfg.lambda_dino:
                was_training = model.training
                model.eval()
                _, soft_codes = extractor.rollout(ids[:, :256])
                gen_video = extractor.decode_last(ids, soft_codes)
                model.train(was_training)
                # 目标与最终协议一致：输入 1 帧真实上下文，其余 16 帧自由预测。
                gen_batch = torch.cat([single[:, :1], gen_video], dim=1)
                if i3d is not None:
                    feats = i3d(gen_batch)
                    generated_features['i3d'].append(feats)
                if dino is not None:
                    feats = dino(gen_batch)
                    generated_features['dino'].append(feats)
                del gen_video, soft_codes, gen_batch
            del ids, labels, out_ce
        distribution_loss = torch.zeros((), device=device)
        for name, features in generated_features.items():
            if not features:
                continue
            feats = torch.cat(features, dim=0)
            fd, mt, ct = spaces[name].compute(feats)
            weight = cfg.lambda_i3d if name == 'i3d' else cfg.lambda_dino
            distribution_loss = distribution_loss + weight * fd
            vals[f'{name}_fd'] = float(fd.detach())
            del feats, fd
        if generated_features:
            distribution_loss.backward()
        vals = {k: v for k, v in vals.items() if v or k == 'ce'}
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        lr = lr_at(step)
        for g in optimizer.param_groups:
            g['lr'] = lr
        optimizer.step()
        step += 1
        vals.update(step=step, lr=lr, grad=float(grad_norm),
                    sec=time.time() - t0, mem_gb=torch.cuda.max_memory_allocated() / 2**30)
        with open(out / 'metrics.jsonl', 'a', encoding='utf-8') as f:
            f.write(json.dumps(vals) + '\n')
        print('[RFDA] ' + ' '.join(f'{k}={v:.6g}' if isinstance(v, float) else f'{k}={v}'
                                   for k, v in vals.items()), flush=True)
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats()
        if args.smoke:
            print('[RFDA] SMOKE_OK', flush=True)
            break
        if step % args.save_every == 0 or step >= total_steps:
            save(step)
    if not args.smoke:
        model.save_pretrained(out, safe_serialization=True)
    print(f'[RFDA] DONE step={step}', flush=True)


if __name__ == '__main__':
    main()
