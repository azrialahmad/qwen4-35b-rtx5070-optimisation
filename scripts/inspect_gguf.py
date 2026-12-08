"""Inspect Qwen4-35B-A3B GGUF metadata and exact per-component byte sizes."""
import glob
import json
import sys
from gguf import GGUFReader

import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pattern = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "models", "Qwen4-35B-A3B-UD-IQ4_XS", "UD-IQ4_XS", "*.gguf")
files = sorted(glob.glob(pattern))
meta = {}
cats = {
    "dense_attn_ssm": 0,
    "shared_exp": 0,
    "router": 0,
    "routed_exp": 0,
    "lm_head": 0,
    "token_embd": 0,
    "engram": 0,
    "mtp": 0,
    "other": 0,
}
layer_exp = {}
layer_dense = {}
sample_names = {k: [] for k in cats}
mtp_details = []

for f in files:
    r = GGUFReader(f)
    if not meta:
        for k, field in r.fields.items():
            if any(
                x in k
                for x in [
                    "arch",
                    "block_count",
                    "expert",
                    "head_count",
                    "embedding_length",
                    "context_length",
                    "key_length",
                    "value_length",
                    "ssm",
                    "full_attention",
                    "mtp",
                    "ngram",
                    "engram",
                    "sparse",
                ]
            ):
                try:
                    val = field.parts[field.data[0]].tolist() if len(field.data) == 1 else [field.parts[i].tolist() for i in field.data[:5]]
                    if isinstance(val, list) and all(isinstance(x, int) and 0 <= x < 256 for x in val):
                        val = bytes(val).decode("utf-8", "ignore")
                    meta[k] = val
                except Exception:
                    pass
    for t in r.tensors:
        n = t.name
        b = t.n_bytes
        if "mtp" in n or "nextn" in n:
            c = "mtp"
            mtp_details.append((n, round(b / 1e6, 2), str(t.tensor_type)))
        elif "per_layer" in n or "engram" in n or "ngram" in n:
            c = "engram"
        elif n == "output.weight":
            c = "lm_head"
        elif n == "token_embd.weight":
            c = "token_embd"
        elif "_exps." in n:
            c = "routed_exp"
        elif "shexp" in n or "shared" in n:
            c = "shared_exp"
        elif "ffn_gate_inp" in n:
            c = "router"
        elif "blk." in n:
            c = "dense_attn_ssm"
        else:
            c = "other"
        cats[c] += b
        if len(sample_names[c]) < 4:
            sample_names[c].append((n, round(b / 1e6, 2), str(t.tensor_type)))
        if n.startswith("blk."):
            blk = int(n.split(".")[1])
            if c == "routed_exp":
                layer_exp[blk] = layer_exp.get(blk, 0) + b
            elif c in ("dense_attn_ssm", "shared_exp", "router"):
                layer_dense[blk] = layer_dense.get(blk, 0) + b

print("=== META ===")
print(json.dumps(meta, indent=2))
print("\n=== CATEGORIES (GB decimal / GiB) ===")
for k, v in cats.items():
    print(f"{k:18s}: {v/1e9:7.3f} GB ({v/2**30:6.2f} GiB)  samples={sample_names[k][:2]}")
tot_dense = cats["dense_attn_ssm"] + cats["shared_exp"] + cats["router"]
print(f"\nNum blk with routed_exp: {len(layer_exp)}, avg exp/layer: {sum(layer_exp.values())/max(1,len(layer_exp))/1e9:.3f} GB")
print(f"Num blk with dense: {len(layer_dense)}, total dense+shared+router: {tot_dense/1e9:.3f} GB ({tot_dense/2**30:.2f} GiB)")
print(f"MTP tensors ({len(mtp_details)}): {mtp_details[:10]}")
