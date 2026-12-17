#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Fast healing lab: many small healing experiments in one process, for quick trial and error.

* The teacher (the original model) is run once over a pool of training windows; its top-k log-probabilities are cached, so every
  experiment only runs the student (no teacher in VRAM, no teacher forward per step).
* The student base (a stock llama.cpp quant dequantised into the HF model) is loaded once per base and reused; each experiment adds
  a fresh LoRA (optionally also per-channel norm scales), trains, scores prose and code windows in-process and appends one JSON line.
* Loss is KL restricted to the teacher's top-k tokens (an approximation; confirm winners with the full loss and llama.cpp).

python heal_lab.py --model-dir <HF> --bases IQ2_XXS=<gguf>,IQ3_XXS=<gguf> --pools wiki=<train.u16>,mixed=<train_mixed.u16> \
    --wiki-test <wiki.test.raw> --code-test <code_eval.txt> --configs configs.json --out results.jsonl --work <dir>
configs.json: list of {"name","base","pool","rank","alpha_mult","lr","steps","batch","micro","seed","targets","sched","norms","init","eval_at"}"""
import argparse, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
import qad_lora as q
import heal_gguf as hg

DEV = "cuda"
TARGETS = {"all": q.ROLES, "mlp": ["gate_proj", "up_proj", "down_proj"], "attn": ["q_proj", "k_proj", "v_proj", "o_proj"]}
DEFAULTS = {"rank": 32, "alpha_mult": 2.0, "lr": 2e-4, "steps": 200, "batch": 8, "micro": 4, "seed": 1234, "targets": "all",
            "sched": "const", "norms": False, "init": "zero", "pool": "wiki", "clip": 0.0, "warmup": 0, "ce": 0.0}


def token_windows(path, tok, window, n, cache):
    if os.path.exists(cache):
        return np.load(cache)
    ids = tok(open(path, encoding="utf-8").read(), add_special_tokens=False)["input_ids"]
    arr = np.array(ids[: len(ids) // window * window], dtype=np.int64).reshape(-1, window)[:n]
    np.save(cache, arr)
    return arr


def u16_windows(path, window, n):
    ids = np.memmap(path, dtype=np.uint32 if path.endswith(".u32") else np.uint16, mode="r")
    return np.asarray(ids[: n * window], dtype=np.int64).reshape(n, window)


@torch.no_grad()
def eval_nll(model, arr, micro=2):
    model.eval()
    out = []
    for i in range(0, len(arr), micro):
        x = torch.from_numpy(arr[i:i + micro]).to(DEV)
        lg = model(input_ids=x).logits.float()
        out.append(F.cross_entropy(lg[:, :-1].transpose(1, 2), x[:, 1:], reduction="none").mean(1).cpu())
        del lg
    torch.cuda.empty_cache()  # give the scoring buffers back before training continues
    return torch.cat(out).numpy()


@torch.no_grad()
def build_teacher_cache(teacher, pool, k, micro, path):
    if os.path.exists(path):
        z = np.load(path)
        return z["vals"], z["idx"]
    vals, idxs = [], []
    for i in range(0, len(pool), micro):
        x = torch.from_numpy(pool[i:i + micro]).to(DEV)
        lp = F.log_softmax(teacher(input_ids=x).logits.float(), -1)
        v, ix = lp.topk(k, -1)
        vals.append(v.half().cpu()); idxs.append(ix.int().cpu())
    vals, idxs = torch.cat(vals).numpy(), torch.cat(idxs).numpy()
    np.savez(path, vals=vals, idx=idxs)
    return vals, idxs


def topk_kl(student_logits, vals, idx):
    """KL over the teacher's top-k tokens; token ids the student has no logit for (padded vocab rows) are ignored."""
    ok = idx < student_logits.shape[-1]
    lq = F.log_softmax(student_logits.float(), -1).gather(-1, idx.long().clamp(max=student_logits.shape[-1] - 1))
    v = vals.float()
    return torch.where(ok, v.exp() * (v - lq), torch.zeros_like(v)).sum(-1).mean()


class NormScale(torch.nn.Module):
    """RMSNorm followed by a trainable per-channel (1 + gamma) factor in float32."""
    def __init__(self, norm):
        super().__init__()
        self.norm = norm
        self.gamma = torch.nn.Parameter(torch.zeros(norm.weight.shape[0], dtype=torch.float32, device=norm.weight.device))

    def forward(self, x):
        y = self.norm(x)
        return (y.float() * (1 + self.gamma)).to(y.dtype)


def wrap_norms(student):
    saved = []
    for layer in student.model.layers:
        for attr in ("input_layernorm", "post_attention_layernorm"):
            saved.append((layer, attr, getattr(layer, attr)))
            setattr(layer, attr, NormScale(getattr(layer, attr)))
    saved.append((student.model, "norm", student.model.norm))
    student.model.norm = NormScale(student.model.norm)
    return saved


def svd_init(model, orig_state, rank, scaling):
    """LoftQ-style start: the adapter begins as the best rank-r fit of (original weight - quantised weight)."""
    for name, mod in model.named_modules():
        if hasattr(mod, "lora_A") and hasattr(mod, "base_layer"):
            key = name.replace("base_model.model.", "", 1) + ".weight"
            r = orig_state[key].to(DEV).float() - mod.base_layer.weight.float()
            U, S, V = torch.svd_lowrank(r, q=rank + 8, niter=3)
            U, S, V = U[:, :rank], S[:rank], V[:, :rank]
            root = S.sqrt() / (scaling ** 0.5)
            mod.lora_B["default"].weight.data.copy_((U * root).to(mod.lora_B["default"].weight.dtype))
            mod.lora_A["default"].weight.data.copy_((root[:, None] * V.T).to(mod.lora_A["default"].weight.dtype))


def lr_at(cfg, step):
    if cfg["warmup"] and step < cfg["warmup"]:
        return cfg["lr"] * (step + 1) / cfg["warmup"]
    if cfg["sched"] == "cosine":
        import math
        p = (step - cfg["warmup"]) / max(1, cfg["steps"] - cfg["warmup"])
        return cfg["lr"] * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))
    return cfg["lr"]


def run_one(cfg, student, cache, evals, orig_state):
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(cfg["seed"])
    saved_norms = wrap_norms(student) if cfg["norms"] else []
    lc = LoraConfig(r=cfg["rank"], lora_alpha=cfg["rank"] * cfg["alpha_mult"], target_modules=TARGETS[cfg["targets"]], lora_dropout=0.0, bias="none")
    model = get_peft_model(student, lc)
    if cfg["init"] == "svd":
        svd_init(model, orig_state, cfg["rank"], cfg["alpha_mult"])
    params = [p for p in model.parameters() if p.requires_grad]
    if cfg["norms"]:
        params += [m.gamma for m in model.modules() if isinstance(m, NormScale)]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=0.0)
    vals, idx, pool = cache
    g = torch.Generator().manual_seed(cfg["seed"])
    curve, t0 = {}, time.perf_counter()
    eval_at = set(cfg.get("eval_at") or [cfg["steps"]])
    kls = []
    for step in range(cfg["steps"]):
        for grp in opt.param_groups:
            grp["lr"] = lr_at(cfg, step)
        model.train()
        opt.zero_grad(set_to_none=True)
        sel = torch.randint(0, len(pool), (cfg["batch"],), generator=g)
        tot = 0.0
        for piece in sel.split(cfg["micro"]):
            x = torch.from_numpy(pool[piece.numpy()]).to(DEV)
            logits = model(input_ids=x).logits
            loss = topk_kl(logits, torch.from_numpy(vals[piece.numpy()]).to(DEV), torch.from_numpy(idx[piece.numpy()]).to(DEV))
            if cfg["ce"]:
                loss = loss + cfg["ce"] * F.cross_entropy(logits[:, :-1].float().transpose(1, 2), x[:, 1:])
            loss = loss * (len(piece) / len(sel))
            loss.backward()
            tot += loss.item()
        if cfg["clip"]:
            torch.nn.utils.clip_grad_norm_(params, cfg["clip"])
        opt.step()
        kls.append(tot)
        if (step + 1) % 25 == 0 or step == 4:
            print(f"  {cfg['name']} step {step + 1}/{cfg['steps']} kl {tot:.3f} {time.perf_counter() - t0:.0f}s vram {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
        if (step + 1) in eval_at:
            curve[step + 1] = {k: float(np.mean(eval_nll(model, a))) for k, a in evals.items()}
    seconds = time.perf_counter() - t0
    final = {k: eval_nll(model, a) for k, a in evals.items()}
    model.base_model.unload()  # back to the plain student
    for layer, attr, orig in saved_norms:
        setattr(layer, attr, orig)
    return {"curve": curve, "seconds": round(seconds, 1), "kl_first": kls[0], "kl_last": float(np.mean(kls[-10:])),
            "final_windows": {k: v.tolist() for k, v in final.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True); ap.add_argument("--bases", required=True); ap.add_argument("--pools", required=True)
    ap.add_argument("--wiki-test", required=True); ap.add_argument("--code-test", required=True); ap.add_argument("--docs-test", help="optional third held-out text (technical prose)"); ap.add_argument("--configs", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--work", required=True)
    ap.add_argument("--pool-windows", type=int, default=1600); ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--topk", type=int, default=64); ap.add_argument("--wiki-eval", type=int, default=64); ap.add_argument("--code-eval", type=int, default=40)
    ap.add_argument("--cache-micro", type=int, default=8, help="windows per teacher forward when building the cache (lower for big vocabularies)")
    ap.add_argument("--student-dtype", default="bf16", choices=["bf16", "fp16"])
    ap.add_argument("--baselines", action="store_true", help="also score the teacher and every base before healing")
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model_dir)
    evals = {"wiki": token_windows(a.wiki_test, tok, a.window, a.wiki_eval, os.path.join(a.work, "eval_wiki.npy")),
             "code": token_windows(a.code_test, tok, a.window, a.code_eval, os.path.join(a.work, "eval_code.npy"))}
    if a.docs_test:
        evals["docs"] = token_windows(a.docs_test, tok, a.window, a.wiki_eval, os.path.join(a.work, "eval_docs.npy"))
    pools = dict(p.split("=", 1) for p in a.pools.split(","))
    bases = dict(b.split("=", 1) for b in a.bases.split(","))
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["name"] for l in open(a.out) if l.strip()}
    cfgs = [{**DEFAULTS, **c} for c in json.load(open(a.configs))]
    cfgs = [c for c in cfgs if c["name"] not in done]
    log = lambda r: open(a.out, "a").write(json.dumps(r) + "\n")

    teacher = q.build_teacher(a.model_dir, DEV, torch.bfloat16)
    caches = {}
    for pname, ppath in pools.items():
        pool = u16_windows(ppath, a.window, a.pool_windows)
        vals, idx = build_teacher_cache(teacher, pool, a.topk, a.cache_micro, os.path.join(a.work, f"teacher_{pname}.npz"))
        caches[pname] = (vals, idx, pool)
        print(f"teacher cache '{pname}': {len(pool)} windows", flush=True)
    t_nll = {k: eval_nll(teacher, v) for k, v in evals.items()}
    if "teacher" not in done:
        log({"name": "teacher", "base": "f16", "final_windows": {k: v.tolist() for k, v in t_nll.items()}, "curve": {}})
    del teacher
    torch.cuda.empty_cache()
    from safetensors import safe_open
    import glob
    orig_state = {}
    if any(c["init"] == "svd" for c in cfgs):
        for shard in sorted(glob.glob(os.path.join(a.model_dir, "*.safetensors"))):
            with safe_open(shard, framework="pt", device="cpu") as f:
                orig_state.update({k: f.get_tensor(k) for k in f.keys() if "layers." in k})
    cfg_json = json.load(open(os.path.join(a.model_dir, "config.json")))
    for bname in sorted({c["base"] for c in cfgs} | (set(bases) if a.baselines else set())):
        dt = torch.bfloat16 if a.student_dtype == "bf16" else torch.float16
        if os.path.isdir(bases[bname]):  # a model folder (for example an unpacked ternary model)
            student = q._load(bases[bname], dt).to(DEV).eval()
        else:  # a quantised GGUF dequantised into the architecture of --model-dir
            student = q._load(a.model_dir, dt).to(DEV).eval()
            hg.load_dequantised(student, bases[bname], cfg_json["num_attention_heads"], cfg_json.get("num_key_value_heads", cfg_json["num_attention_heads"]))
        if a.baselines and f"base:{bname}" not in done:
            log({"name": f"base:{bname}", "base": bname, "final_windows": {k: eval_nll(student, v).tolist() for k, v in evals.items()}, "curve": {}})
            print(f"base {bname} scored", flush=True)
        for cfg in [c for c in cfgs if c["base"] == bname]:
            res = run_one(cfg, student, caches[cfg["pool"]], evals, orig_state)
            log({**cfg, **res})
            c = res["curve"].get(cfg["steps"], {})
            print(f"{cfg['name']}: {res['seconds']}s  kl {res['kl_first']:.3f}->{res['kl_last']:.3f}  nll {c}", flush=True)
        del student
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
