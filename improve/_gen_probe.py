import sys, torch
sys.path.insert(0, "C:/SCI/iVideoGPT")
from transformers import AutoConfig, AutoModelForCausalLM
from safetensors.torch import load_file

cfg = AutoConfig.from_pretrained("configs/llama/config.json")
cfg.vocab_size = 16386
m = AutoModelForCausalLM.from_config(cfg).cuda().eval()
m.load_state_dict(load_file("pretrained_models/ivideogpt-bair-64-act-free/transformer/model.safetensors"), strict=True)

orig_p = m.prepare_inputs_for_generation
def p(input_ids, past_key_values=None, attention_mask=None, **kw):
    print("  prep: past" if past_key_values is not None else "  prep: first",
          "am", None if attention_mask is None else tuple(attention_mask.shape),
          "pos", kw.get("position_ids"))
    return orig_p(input_ids, past_key_values=past_key_values, attention_mask=attention_mask, **kw)
m.prepare_inputs_for_generation = p

ids = torch.zeros((2, 256), dtype=torch.long, device="cuda")
kw = dict(do_sample=True, temperature=1.0, top_k=100, max_new_tokens=4, pad_token_id=50256)
print("BEFORE")
m.generate(ids, **kw)

from improve.rollout import RolloutConfig, install
from improve.schedule import Curriculum
from improve.consistency import ConsistencyConfig
cur = Curriculum(p_max=0.0, k_min=2, k_max=8, warmup_steps=0, ramp_steps=1, seed=0)
install(m, RolloutConfig(ctx_len=256, cons=ConsistencyConfig(lam=0.0)), cur, log=print)
m.prepare_inputs_for_generation = p
print("AFTER")
try:
    m.generate(ids, **kw)
except Exception as e:
    print("ERR", type(e).__name__, e)
