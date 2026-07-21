# Reproduction configs

Each JSON pins the run-specific flags for one paper setting. The PoLoRA optimizer
knobs (`ns_steps=8`, `higham_iters=8`, `beta1=0.9`, `curvature_beta=0.99`,
`delta=1e-4`) are the optimizer's **defaults**, so a config only carries
model / data / rank / lr / schedule.

```bash
python train.py --config configs/llama32_openmath_r256.json
# any field can be overridden on the CLI, e.g. --max_steps 1000 for a quick check
```

## Reproductions (Llama-3.2-1B — a single 1B model)

| config | task | r | lr | speedup vs AdamW |
|---|---|---|---|---|
| `llama32_openmath_r256.json` | Math | 256 | 1e-2 | 1.63× |
| `llama32_openmath_r128.json` | Math | 128 | 1e-2 | 1.52× |
| `llama32_openmath_r64.json`  | Math | 64  | 1e-2 | 1.54× |
| `llama32_openmath_r32.json`  | Math | 32  | 1e-2 | 1.48× |
| `llama32_opc_r256.json`      | Code (OpenCoder) | 256 | 3e-3 | 1.55× |

The Math ladder is the **LR-transfer** result: PoLoRA's loss-minimizing lr stays at
`1e-2` across rank (AdamW's drifts). Speedup = (horizon) / (steps to reach AdamW's
best-lr final loss); horizon = 9000 steps.

## Data

Configs point at pre-packed Arrow caches under `data/`. Build them once with
`prepare_data.py` (see `--help`): it tokenizes + sequence-packs the train side and
pad-masks the eval side (response-only loss). OpenMathInstruct-2 (math) and
OpenCoder `opc-sft-stage2` (code) are both public on the HF Hub.

## Also in the paper (not shipped as ready-to-run configs)

Reproducible with more compute / other bases; numbers as reported in the paper:
- **Model breadth** (code, r=256): OLMo-2-1B 1.61×, Qwen2.5-1.5B 1.30×, Llama-3-8B 1.20× (8B needs more memory).
- **Task shift** (Qwen2.5-1.5B, r=256): code 1.30× → Bengali OOD 1.73×.
