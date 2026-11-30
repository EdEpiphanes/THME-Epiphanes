#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Heal a llama.cpp-quantised model with LoRA distillation (our recipe: KL from the unquantised model).

  student = the HF model whose projection weights are replaced by the dequantised weights of a quantised GGUF
            (any type gguf-py can dequantise, e.g. IQ2_XXS), frozen, plus LoRA adapters on q, k, v, o, gate, up, down
  teacher = the original model
  loss    = KL(teacher || student) on next-token distributions, only the adapters train

Writes <out>/merged (f16 safetensors, adapter folded in) and <out>/adapter. Score it by converting <out>/merged to an f16
GGUF and running llama-perplexity: the merged weights equal quantised base plus adapter, applied exactly.
python scripts/train/heal_gguf.py --model-dir <HF> --gguf <quant.gguf> --train-tokens <u16> --out <dir> --steps 400
(needs gguf-py on PYTHONPATH, e.g. the llama.cpp checkout's gguf-py folder)"""
import argparse, json, os, shutil, time
import numpy as np
import torch

import qad_lora as q

HF = {"attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj", "attn_output": "self_attn.o_proj",
      "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj",
      "attn_norm": "input_layernorm", "ffn_norm": "post_attention_layernorm"}


def unpermute(w, n_head):
    """Inverse of convert_hf_to_gguf's rotary row permutation for q and k."""
    return w.reshape(n_head, w.shape[0] // n_head // 2, 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)


def load_dequantised(student, gguf_path, n_head, n_kv):
    import gguf
    from gguf import quants
    params = dict(student.named_parameters())
    reader = gguf.GGUFReader(gguf_path)
    done, errs = 0, []
    for t in reader.tensors:
        name = t.name
        if name == "token_embd.weight":
            target = "model.embed_tokens.weight"
        elif name == "output_norm.weight":
            target = "model.norm.weight"
        elif name == "output.weight":
            target = "lm_head.weight"
        elif name.startswith("blk."):
            _, i, rest = name.split(".", 2)
            key = rest.rsplit(".", 1)[0]
            if key not in HF:
                print("skip", name); continue
            target = f"model.layers.{i}.{HF[key]}.weight"
        else:
            print("skip", name); continue
        if target not in params:
            print("no param for", target); continue
        data = t.data
        w = quants.dequantize(data, t.tensor_type) if t.tensor_type not in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16) else np.asarray(data, dtype=np.float32)
        w = np.asarray(w, dtype=np.float32).reshape(params[target].shape)
        if name.endswith("attn_q.weight"):
            w = unpermute(w, n_head)
        elif name.endswith("attn_k.weight"):
            w = unpermute(w, n_kv)
        ref = params[target].detach().float().cpu().numpy()
        errs.append((target, float(np.linalg.norm(w - ref) / (np.linalg.norm(ref) + 1e-12))))
        params[target].data.copy_(torch.from_numpy(w).to(params[target].dtype))
        done += 1
    return done, errs


def save_merged_checkpoint(model, model_dir, path):
    """Write the model with the LoRA folded in as a plain HF folder (bf16), without touching the training state."""
    from safetensors.torch import save_file
    os.makedirs(path, exist_ok=True)
    sd = {}
    with torch.no_grad():
        for name, mod in model.named_modules():
            if hasattr(mod, "lora_A") and hasattr(mod, "base_layer"):
                base = mod.base_layer.weight.float()
                delta = (mod.lora_B["default"].weight.float() @ mod.lora_A["default"].weight.float()) * mod.scaling["default"]
                key = name.replace("base_model.model.", "", 1) + ".weight"
                sd[key] = (base + delta).to(torch.bfloat16).cpu().contiguous()
        for name, p in model.named_parameters():
            key = name.replace("base_model.model.", "", 1)
            if "lora_" in key or ".base_layer." in key or key in sd or key == "lm_head.weight":
                continue
            sd[key] = p.detach().to(torch.bfloat16).cpu().contiguous()
    save_file(sd, os.path.join(path, "model.safetensors"), metadata={"format": "pt"})
    for f in os.listdir(model_dir):
        if f.endswith(".json") and f != "model.safetensors.index.json" or f in ("merges.txt",):
            shutil.copy(os.path.join(model_dir, f), path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True); ap.add_argument("--gguf"); ap.add_argument("--student-dir", help="HF folder whose weights are already quantised (our own formats); replaces --gguf"); ap.add_argument("--train-tokens", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--steps", type=int, default=400); ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--micro", type=int, default=2); ap.add_argument("--window", type=int, default=512); ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--save-at", default="", help="comma list of steps at which to write merged bf16 checkpoints to <out>/ckpt-<step>"); ap.add_argument("--rank", type=int, default=32); ap.add_argument("--alpha", type=float, default=64); ap.add_argument("--seed", type=int, default=1234)
    a = ap.parse_args()
    dev = "cuda"
    os.makedirs(a.out, exist_ok=True)
    cfg = json.load(open(os.path.join(a.model_dir, "config.json")))
    ids = np.memmap(a.train_tokens, dtype=np.uint16, mode="r")
    n_win = len(ids) // a.window
    train = torch.from_numpy(np.asarray(ids[: n_win * a.window], dtype=np.int64)).reshape(n_win, a.window)
    teacher = q.build_teacher(a.model_dir, dev, torch.bfloat16)
    if a.student_dir:
        student = q._load(a.student_dir, torch.bfloat16).to(dev).eval()
        ref = dict(teacher.named_parameters())
        errs = [(n, float((p.float() - ref[n].float()).norm() / ref[n].float().norm())) for n, p in student.named_parameters() if p.dim() == 2 and "layers" in n]
        rel = sorted(e for _, e in errs)
        print(f"student from {os.path.basename(a.student_dir)}; weight relative error min {rel[0]:.3f} median {rel[len(rel)//2]:.3f} max {rel[-1]:.3f}", flush=True)
    else:
        student = q._load(a.model_dir, torch.bfloat16).to(dev).eval()
        done, errs = load_dequantised(student, a.gguf, cfg["num_attention_heads"], cfg.get("num_key_value_heads", cfg["num_attention_heads"]))
        rel = sorted(e for _, e in errs)
        print(f"loaded {done} tensors from {os.path.basename(a.gguf)}; weight relative error min {rel[0]:.3f} median {rel[len(rel)//2]:.3f} max {rel[-1]:.3f}", flush=True)
    saves = {int(x) for x in a.save_at.split(",") if x.strip()}
    model = q.add_lora(student, a.rank, a.alpha, a.seed)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    model.train()
    log, started = [], time.perf_counter()
    for step, idx in enumerate(q.batch_indices(a.seed, len(train), a.batch, a.steps)):
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for piece in idx.split(a.micro):
            x = train[piece].to(dev)
            with torch.no_grad():
                t_logits = teacher(input_ids=x).logits
            loss = q.kl_loss(t_logits, model(input_ids=x).logits) * (len(piece) / len(idx))
            loss.backward()
            step_loss += loss.item()
        opt.step()
        log.append(step_loss)
        if (step + 1) in saves:
            save_merged_checkpoint(model, a.model_dir, os.path.join(a.out, f"ckpt-{step + 1}"))
            print(f"saved merged checkpoint at step {step + 1}", flush=True)
        if step % 20 == 0 or step == a.steps - 1:
            print(f"step {step} kl {step_loss:.4f} elapsed {time.perf_counter() - started:.0f}s", flush=True)
    model.save_pretrained(os.path.join(a.out, "adapter"))
    merged = q.merge(model).to(torch.float16)
    merged.save_pretrained(os.path.join(a.out, "merged"), safe_serialization=True)
    for f in os.listdir(a.model_dir):
        if f.startswith("tokenizer") or f in ("merges.txt", "vocab.json", "special_tokens_map.json", "generation_config.json"):
            shutil.copy(os.path.join(a.model_dir, f), os.path.join(a.out, "merged"))
    json.dump({"kl_first": log[0], "kl_last": sum(log[-10:]) / len(log[-10:]), "steps": a.steps, "seconds": time.perf_counter() - started,
               "weight_rel_err_median": rel[len(rel) // 2]}, open(os.path.join(a.out, "result.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
