"""Minimal Polora usage on a PEFT LoRA model.

Polora is a torch.optim.Optimizer constructed directly from the PEFT model;
it discovers the LoRA (A, B) pairs itself. Any HuggingFace causal LM works.
Seed the global RNG before building the model for reproducible LoRA init;
the optimizer itself is deterministic.
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

from polora import Polora

torch.manual_seed(0)

# Small ungated default; swap in any causal LM (meta-llama/Llama-3.2-1B is gated).
model_name = "HuggingFaceTB/SmolLM2-135M"
tok = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)
model = get_peft_model(
    model, LoraConfig(r=256, lora_alpha=256, target_modules="all-linear")
)

# model.to("cuda")  # move before building the optimizer

opt = Polora(model, lr=1e-2)

# One illustrative step (replace with your own dataloader).
batch = tok(["2 + 2 = 4"], return_tensors="pt")
batch["labels"] = batch["input_ids"].clone()
loss = model(**batch).loss
loss.backward()
opt.step()
opt.zero_grad()
print(f"step ok — loss = {loss.item():.4f}")
