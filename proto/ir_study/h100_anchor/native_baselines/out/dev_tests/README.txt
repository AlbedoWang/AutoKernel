Development runs of the P3 suite before the final matrix (out/*.log, out/*.jsonl), kept as records; their code differs
from the final files where noted.

u.jsonl row 1 (rel_err 6.56e-2, C4 S=1024): ulysses.py before the fix in build(): the HF model was cast whole to bf16,
which also casts the rotary module's inv_freq buffer, so RoPE angles were rounded (position p off by up to p * 2^-9 rad).
Located with the single-GPU scripts here (ds_env, CUDA_VISIBLE_DEVICES=0, C4 S=1024 export), outputs as printed:
  debug_hf.py   x vs ref 0.5049; HF bf16 layer vs ref: default 6.571e-02, cudnn 6.571e-02, math 6.571e-02
  debug_hf2.py  fp32 unrounded 1.900e-03; fp32 with bf16-rounded weights + x 4.149e-03; bf16 6.571e-02
  debug_hf3.py  per-module bf16 vs fp32 (same bf16-rounded weights): q_proj 2.875e-03, attention core output 1.390e-01,
                mlp 9.435e-02, X1 6.559e-02 (both runs cast the whole model, inv_freq included, to their dtype)
  debug_hf4.py  fp32 q/k/v after fp32 RoPE, SDPA bf16 vs fp32 on the same q/k/v: flash 4.373e-03, cudnn 4.376e-03,
                math 4.296e-03, efficient 4.376e-03 -> attention kernels fine, the error is upstream of SDPA (RoPE angles)
Fix: build() keeps model.rotary_emb in fp32 and casts only the layer to bf16 (u.jsonl rows 2-4: 5.73e-3).
explore_titan.py: the first TorchTitan construction probe (parameter / state-dict DTensor placements); u*.log, t*.log:
the single runs that preceded run.sh.
