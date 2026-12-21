"""Phase 0: peak VRAM and step time for one LeRobot policy, with our input shapes.

Weights are random: memory and speed do not depend on their values, so no checkpoint is downloaded.
"""
import argparse
import json
import time

import torch
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.factory import make_policy_config
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

STATE, ACTION, IMG = 24, 20, 224

p = argparse.ArgumentParser()
p.add_argument("--mode", choices=["lora", "expert", "full", "infer"], required=True)
p.add_argument("--chunk", type=int, default=16)
p.add_argument("--batch", type=int, default=1)
p.add_argument("--steps", type=int, default=8)
p.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default="bf16")
p.add_argument("--tf32", action="store_true", help="faster, slightly less exact fp32 matrix multiplies")
a = p.parse_args()
DTYPE = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[a.precision]
torch.backends.cuda.matmul.allow_tf32 = a.tf32

cfg = make_policy_config(
    "smolvla", chunk_size=a.chunk, n_action_steps=a.chunk, load_vlm_weights=False, device="cuda",
    train_expert_only=a.mode != "full", freeze_vision_encoder=a.mode != "full",
    input_features={
        "observation.images.top": PolicyFeature(FeatureType.VISUAL, (3, IMG, IMG)),
        "observation.images.side": PolicyFeature(FeatureType.VISUAL, (3, IMG, IMG)),
        "observation.state": PolicyFeature(FeatureType.STATE, (STATE,)),
    },
    output_features={"action": PolicyFeature(FeatureType.ACTION, (ACTION,))},
)
torch.manual_seed(0)
policy = SmolVLAPolicy(cfg)
if a.mode == "lora":
    from peft import LoraConfig, get_peft_model
    policy = get_peft_model(policy, LoraConfig(r=16, lora_alpha=16, **policy._get_default_peft_targets()))
# The pretrained VLM is stored in bf16, the expert and heads in fp32.
for n, q in policy.named_parameters():
    if ".vlm." in n and not q.requires_grad:
        q.data = q.data.to(DTYPE)
    elif a.precision == "fp16" and q.requires_grad:
        q.data = q.data.float()  # fp16 loss scaling needs fp32 trainable weights; LeRobot keeps some in bf16
policy.to("cuda")

B = a.batch
batch = {
    "observation.images.top": torch.rand(B, 3, IMG, IMG, device="cuda"),
    "observation.images.side": torch.rand(B, 3, IMG, IMG, device="cuda"),
    "observation.state": torch.randn(B, STATE, device="cuda"),
    "observation.language.tokens": torch.randint(0, 1000, (B, 8), device="cuda"),
    "observation.language.attention_mask": torch.ones(B, 8, dtype=torch.bool, device="cuda"),
}
out = {"mode": a.mode, "precision": a.precision, "tf32": a.tf32, "chunk": a.chunk, "batch": B,
       "params_M": round(sum(q.numel() for q in policy.parameters()) / 1e6, 1),
       "trainable_M": round(sum(q.numel() for q in policy.parameters() if q.requires_grad) / 1e6, 2)}
times = []
try:
    if a.mode == "infer":
        policy.eval()
        for _ in range(a.steps):
            t = time.perf_counter()
            with torch.no_grad(), torch.autocast("cuda", DTYPE, enabled=a.precision != "fp32"):
                act = policy.predict_action_chunk(dict(batch))
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t)
        out["output_shape"] = list(act.shape)
    else:
        batch["action"] = torch.randn(B, a.chunk, ACTION, device="cuda")
        opt = torch.optim.AdamW([q for q in policy.parameters() if q.requires_grad], lr=1e-4)
        policy.train()
        scaler = torch.amp.GradScaler("cuda", enabled=a.precision == "fp16")
        for _ in range(a.steps):
            t = time.perf_counter()
            with torch.autocast("cuda", DTYPE, enabled=a.precision != "fp32"):
                loss, _ = policy.forward(dict(batch))
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            opt.zero_grad()
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t)
        out["loss"] = round(loss.item(), 3)
    out["ms_per_step"] = round(1000 * sorted(times[2:])[len(times[2:]) // 2], 1)
except torch.cuda.OutOfMemoryError:
    out["OOM"] = True
out["peak_alloc_GB"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
out["peak_reserved_GB"] = round(torch.cuda.max_memory_reserved() / 1e9, 2)
print(json.dumps(out))
