"""RFDA: 自由轨迹上的可微分布对齐。

训练时使用真实前缀和模型自己的离散历史；只对最后一个采样 token 保留梯度，
通过 Gumbel-Softmax + straight-through 和冻结 tokenizer 解码到视频，计算
I3D / DINOv2 的一阶、二阶统计距离。推理路径不变。
"""
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F


def safe_sqrtm(a, eps=1e-5):
    """对称矩阵平方根，使用 float64 特征分解并做 PSD 投影。"""
    a = ((a + a.transpose(-1, -2)) * 0.5).double()
    d = a.shape[-1]
    a = a + torch.eye(d, dtype=a.dtype, device=a.device) * eps
    vals, vecs = torch.linalg.eigh(a)
    vals = vals.clamp_min(eps).sqrt()
    out = (vecs * vals.unsqueeze(-2)) @ vecs.transpose(-1, -2)
    return out.float()


def frechet_loss(mu_g, m2_g, mu_r, sigma_r, ema_mu, ema_m2, beta=0.99, eps=1e-4):
    """用跨 batch EMA 估计生成侧协方差；仅当前 batch 的统计量携带梯度。"""
    mu = beta * ema_mu.detach() + (1.0 - beta) * mu_g.float()
    m2 = beta * ema_m2.detach() + (1.0 - beta) * m2_g.float()
    sigma = m2 - mu.outer(mu)
    d = mu.numel()
    sigma = (sigma + sigma.T) * 0.5 + torch.eye(d, device=mu.device) * eps
    sr = (sigma_r + sigma_r.T) * 0.5 + torch.eye(d, device=mu.device) * eps
    root_sr = safe_sqrtm(sr, eps)
    middle = root_sr @ sigma @ root_sr
    cov_term = torch.trace(sigma + sr - 2.0 * safe_sqrtm(middle, eps))
    mean_term = (mu - mu_r).square().sum()
    loss = mean_term + cov_term
    return loss, mu.detach(), m2.detach(), mean_term.detach(), cov_term.detach()


class FDSpace:
    def __init__(self, name, reference, dim, device, beta=0.99, eps=1e-4):
        self.name = name
        self.beta = beta
        self.eps = eps
        self.dim = dim
        self.mu_r = reference[0].float().to(device)
        self.sigma_r = reference[1].float().to(device)
        self.ema_mu = torch.zeros(dim, device=device)
        self.ema_m2 = torch.zeros(dim, dim, device=device)
        self.count = 0

    def compute(self, feats):
        n, d = feats.shape
        if d != self.dim or n < 2:
            raise ValueError(f"{self.name}: feature shape {tuple(feats.shape)}, expected N>=2,D={self.dim}")
        mu = feats.float().mean(0)
        m2 = feats.float().T @ feats.float() / n
        if self.count == 0:
            self.ema_mu.copy_(mu.detach())
            self.ema_m2.copy_(m2.detach())
        loss, new_mu, new_m2, mt, ct = frechet_loss(
            mu, m2, self.mu_r, self.sigma_r, self.ema_mu, self.ema_m2, self.beta, self.eps)
        self.ema_mu, self.ema_m2 = new_mu, new_m2
        self.count += 1
        return loss, mt, ct

    def state_dict(self):
        return dict(name=self.name, ema_mu=self.ema_mu.cpu(), ema_m2=self.ema_m2.cpu(),
                    count=self.count, mu_r=self.mu_r.cpu(), sigma_r=self.sigma_r.cpu())

    def load_state_dict(self, state):
        self.ema_mu.copy_(state['ema_mu'].to(self.ema_mu.device))
        self.ema_m2.copy_(state['ema_m2'].to(self.ema_m2.device))
        self.count = int(state['count'])


@dataclass
class RFDAConfig:
    i3d_path: str = 'pretrained_models/i3d/i3d_torchscript.pt'
    dino_path: str = 'outputs/rfda_cache/dinov2_vits14.pt'
    lambda_i3d: float = 0.0
    lambda_dino: float = 0.0
    n_frames: int = 4
    tau: float = 1.0
    top_k: int = 100
    temperature: float = 1.0
    beta: float = 0.99
    log_every: int = 20
    ref_batches: int = 0
    # 只用一阶矩的临时模式不开放：协方差正是训练目标的一部分。


def _detach_past(past):
    return tuple(tuple(t.detach() for t in layer) for layer in past) if past is not None else None


class DifferentiableRollout:
    def __init__(self, model, vq, cfg, context_tokens=256):
        self.model = model
        self.vq = vq
        self.cfg = cfg
        self.context_tokens = context_tokens
        self.sdf_id = model.config.vocab_size - 1
        self.n_dyn = 16
        self.device = next(model.parameters()).device

    def _topk_logits(self, logits):
        logits = logits.float() / self.cfg.temperature
        k = min(self.cfg.top_k, logits.shape[-1])
        threshold = torch.topk(logits, k, dim=-1).values[..., -1:]
        return logits.masked_fill(logits < threshold, -1e4)

    def _forward_logits(self, input_ids=None, inputs_embeds=None, past=None, grad=False):
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx:
            out = self.model(input_ids=input_ids, inputs_embeds=inputs_embeds,
                             past_key_values=past, use_cache=True, return_dict=True)
            return out.logits[:, -1].float(), out.past_key_values

    def rollout(self, ctx_ids):
        """16 个动态码全部可微；KV cache 截断，损失覆盖整段自由轨迹。"""
        b = ctx_ids.shape[0]
        total_tokens = self.cfg.n_frames * (self.n_dyn + 1)
        logits, past = self._forward_logits(input_ids=ctx_ids)
        tokens = []
        sdf = torch.full((b, 1), self.sdf_id, dtype=torch.long, device=self.device)
        sdf_emb = self.model.get_input_embeddings()(sdf)
        soft_codes = []
        weight = self.vq.dynamics_quantize.embedding.weight
        for j in range(total_tokens):
            if j % (self.n_dyn + 1) == 0:
                emb = sdf_emb
                tokens.append(sdf)
            else:
                filtered = self._topk_logits(logits)
                gumbel = -torch.empty_like(filtered).exponential_().log()
                probs = F.softmax((filtered + gumbel) / self.cfg.tau, dim=-1)
                hard = torch.multinomial(probs.detach(), 1)
                st = F.one_hot(hard.squeeze(-1), probs.shape[-1]).to(probs.dtype)
                st = st + probs - probs.detach()
                # Gumbel-ST 的期望值；代码本偏移在此处显式处理。
                soft = st[:, self.vq.num_vq_embeddings:self.vq.num_vq_embeddings + self.vq.num_dyn_embeddings] @ weight
                soft_codes.append(soft)
                tokens.append(hard)
                emb = self.model.get_input_embeddings()(hard)
            grad = j < total_tokens - 1
            logits, new_past = self._forward_logits(inputs_embeds=emb, past=past, grad=grad)
            past = _detach_past(new_past)
        ids = torch.cat(tokens, dim=1)
        codes = torch.stack(soft_codes, dim=1).reshape(b, self.cfg.n_frames, self.n_dyn, -1)
        return ids, codes

    def decode_last(self, all_ids, soft_codes):
        """用全部可微动态码解码自由轨迹，真实上下文仅作条件。"""
        b = all_ids.shape[0]
        ctx = all_ids[:, :self.context_tokens]
        with torch.no_grad():
            quant = self.vq.quantize.embedding(ctx)
            quant = quant.reshape(b, 16, 16, self.vq.vq_embed_dim).permute(0, 3, 1, 2)
            quant2 = self.vq.post_quant_conv(quant)
            _, cond_features = self.vq.decoder(quant2, return_features=True)
            cond_features = [f.unsqueeze(1).repeat(1, self.cfg.n_frames, 1, 1, 1).reshape(
                -1, *f.shape[-3:]) for f in cond_features]
        codes = soft_codes.reshape(-1, self.n_dyn, self.vq.vq_embed_dim)
        quant2_d = self.vq.post_quant_linear(codes)
        p, c = self.vq.patch_size, self.vq.dyna_latent_channels
        h = w = 16
        quant2_d = quant2_d.reshape(-1, h // p, w // p, p, p, c)
        quant2_d = torch.einsum('nhwpqc->nchpwq', quant2_d).reshape(-1, c, h, w)
        dec = self.vq.cond_decoder(quant2_d, cond_features)
        return dec.reshape(b, self.cfg.n_frames, 3, 64, 64).clamp(0, 1)


class DinoFeatures(torch.nn.Module):
    def __init__(self, path):
        super().__init__()
        # PyTorch 2.2 可直接加载已保存的完整模型，运行机无需重新联网。
        self.net = torch.load(path, map_location='cpu').eval()
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, video):
        b, t, c, h, w = video.shape
        x = video.reshape(b * t, c, h, w)
        x = F.interpolate(x, size=(224, 224), mode='bicubic', align_corners=False)
        x = (x - self.mean) / self.std
        feats = self.net(x).float().reshape(b, t, -1).mean(1)
        return feats


class I3DFeatures(torch.nn.Module):
    def __init__(self, path):
        super().__init__()
        self.net = torch.jit.load(path, map_location='cpu').eval()
        for p in self.net.parameters():
            p.requires_grad_(False)

    def forward(self, video):
        x = video.permute(0, 2, 1, 3, 4).contiguous() * 255.0
        return self.net(x, rescale=True, resize=True, return_features=True).float()
