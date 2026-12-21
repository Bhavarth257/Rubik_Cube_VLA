"""Phase 0: can pi0 / pi0-FAST run or train on a small GPU with 4-bit (nf4) weights?

Random weights, created layer by layer on the GPU: no checkpoint download and little system RAM.
This measures memory and speed only. It says nothing about the quality of a 4-bit model.
"""
import argparse
import importlib.util
import json
import re
import sys
import time
from types import SimpleNamespace

import bitsandbytes as bnb
import torch
from torch import nn
from transformers.initialization import no_init_weights

p = argparse.ArgumentParser()
p.add_argument("--policy", choices=["pi0", "pi0_fast"], required=True)
p.add_argument("--mode", choices=["infer", "lora"], required=True)
p.add_argument("--chunk", type=int, default=16)
p.add_argument("--fast-tokens", type=int, default=256, help="pi0-FAST action tokens per chunk (LeRobot max is 256)")
p.add_argument("--steps", type=int, default=5)
p.add_argument("--weights", choices=["nf4", "int8"], default="nf4")
p.add_argument("--no-ckpt", action="store_true", help="LoRA without gradient checkpointing: faster, more memory")
p.add_argument("--batch", type=int, default=1)
p.add_argument("--small", action="store_true", help="pi0 with a 300M language model, to compare weight formats")
a = p.parse_args()

# LeRobot reads `<linear>.weight.dtype` to choose a cast; 4-bit weights report uint8. Patch in memory only.
name = f"lerobot.policies.{a.policy}.modeling_{a.policy}"
spec = importlib.util.find_spec(name)
src, n_patched = re.subn(r"[\w.\[\]]+\.(?:q_proj|o_proj|up_proj)\.weight\.dtype", "torch.bfloat16",
                         open(spec.origin).read())
assert n_patched >= 3, n_patched
mod = importlib.util.module_from_spec(spec)
sys.modules[name] = mod
exec(compile(src, spec.origin, "exec"), mod.__dict__)
for cls in ("PaliGemmaWithExpertModel", "PI0FastPaliGemma"):
    if hasattr(mod, cls):
        getattr(mod, cls).to_bfloat16_for_selected_params = lambda self, precision=None: None

out = {"policy": a.policy, "mode": a.mode, "chunk": a.chunk, "weights": a.weights, "checkpointing": not a.no_ckpt}
torch.manual_seed(0)
with no_init_weights():
    if a.policy == "pi0":
        from lerobot.policies.pi0.configuration_pi0 import PI0Config
        cfg = PI0Config(paligemma_variant="gemma_300m" if a.small else "gemma_2b", chunk_size=a.chunk, n_action_steps=a.chunk, dtype=torch.bfloat16, device="cuda")
        model = mod.PI0Pytorch(cfg)
        model.paligemma_with_expert.gemma_expert.lm_head = None  # 263M parameters, never used by pi0
    else:
        from lerobot.policies.pi0_fast.configuration_pi0_fast import PI0FastConfig
        cfg = PI0FastConfig(chunk_size=a.chunk, n_action_steps=a.chunk, dtype=torch.bfloat16, device="cuda")
        tok = SimpleNamespace(bos_token_id=2, convert_tokens_to_ids=lambda s: -1)  # -1: never stop early
        model = mod.PI0FastPytorch(cfg, paligemma_tokenizer=tok)
        out["fast_tokens"] = a.fast_tokens
pali = model.paligemma_with_expert.paligemma
pali.lm_head.weight = pali.model.language_model.embed_tokens.weight  # tied in PaliGemma
out["params_M"] = round(sum(q.numel() for q in model.parameters()) / 1e6)

keep = {"lm_head", "action_in_proj", "action_out_proj", "state_proj", "action_time_mlp_in", "action_time_mlp_out"}
for parent in list(model.modules()):
    for cname, child in list(parent.named_children()):
        if type(child) is nn.Linear and cname not in keep:
            shape = (child.in_features, child.out_features, child.bias is not None)
            if a.weights == "nf4":
                q = bnb.nn.Linear4bit(*shape, compute_dtype=torch.bfloat16, quant_type="nf4", device="meta")
            else:
                q = bnb.nn.Linear8bitLt(*shape, has_fp16_weights=False, device="meta")
            w = torch.randn(child.out_features, child.in_features, dtype=torch.bfloat16) * 0.02
            q.weight = (bnb.nn.Params4bit(w, requires_grad=False, quant_type="nf4") if a.weights == "nf4"
                        else bnb.nn.Int8Params(w, requires_grad=False, has_fp16_weights=False))
            if child.bias is not None:
                q.bias = nn.Parameter(torch.zeros(child.out_features, dtype=torch.bfloat16), requires_grad=False)
            setattr(parent, cname, q.to("cuda"))
done = {}
for m in model.modules():
    for k, q in list(m._parameters.items()):
        if q is None or q.device.type == "cuda":
            continue
        if id(q) not in done:
            big = q.numel() > 50e6
            t = torch.empty(q.shape, dtype=torch.bfloat16 if big else torch.float32, device="cuda").normal_(0, 0.02)
            done[id(q)] = nn.Parameter(t, requires_grad=False)
        m._parameters[k] = done[id(q)]
    for k, b in list(m._buffers.items()):
        if b is not None:
            m._buffers[k] = b.to("cuda")
torch.cuda.empty_cache()
out["weights_GB"] = round(torch.cuda.memory_allocated() / 1e9, 2)
torch.cuda.reset_peak_memory_stats()

B = a.batch
out.update(batch=B, small=a.small)
images = [torch.rand(B, 3, 224, 224, device="cuda") * 2 - 1 for _ in range(2)]
img_masks = [torch.ones(B, dtype=torch.bool, device="cuda") for _ in range(2)]
tokens = torch.randint(3, 1000, (B, 48), device="cuda")
masks = torch.ones(B, 48, dtype=torch.bool, device="cuda")
state = torch.randn(B, 32, device="cuda")

times = []
try:
    if a.mode == "infer":
        model.eval()
        step = (lambda: model.sample_actions(images, img_masks, tokens, masks, state)) if a.policy == "pi0" else (
            lambda: model.sample_actions_fast_kv_cache(images, img_masks, tokens, masks, max_decoding_steps=a.fast_tokens))
    else:
        from peft import LoraConfig, get_peft_model
        core = model
        model = get_peft_model(core, LoraConfig(
            r=16, lora_alpha=16, target_modules=r".*(language_model|gemma_expert).*self_attn\.(q|v)_proj"))
        for n, q in model.named_parameters():
            if any(s in n for s in keep - {"lm_head"}):
                q.requires_grad_(True)
        if not a.no_ckpt:
            core.gradient_checkpointing_enable()
        model.train()
        params = [q for q in model.parameters() if q.requires_grad]
        out["trainable_M"] = round(sum(q.numel() for q in params) / 1e6, 2)
        opt = torch.optim.AdamW(params, lr=1e-4)

        def step():
            if a.policy == "pi0":
                act = torch.randn(B, a.chunk, 32, device="cuda")
                loss = core(images, img_masks, tokens, masks, state, act, torch.randn_like(act),
                            torch.rand(B, device="cuda")).mean()
            else:
                ft = torch.randint(3, 1000, (B, a.fast_tokens), device="cuda")
                loss = core(images, img_masks, tokens, masks, ft, torch.ones_like(ft, dtype=torch.bool))["loss"]
            loss.backward()
            assert all(q.grad is not None for q in params if q.requires_grad), "a trainable weight got no gradient"
            opt.step()
            opt.zero_grad()
            return loss
    for _ in range(a.steps):
        t = time.perf_counter()
        with torch.autocast("cuda", torch.bfloat16):
            r = step()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t)
    out["finite"] = bool(torch.isfinite(r.float()).all())
    out["ms_per_step"] = round(1000 * sorted(times[1:])[len(times[1:]) // 2])
except torch.cuda.OutOfMemoryError as e:
    out["OOM"] = str(e).split(". ")[0]
out["peak_alloc_GB"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
out["peak_reserved_GB"] = round(torch.cuda.max_memory_reserved() / 1e9, 2)
print(json.dumps(out))
