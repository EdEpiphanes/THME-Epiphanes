#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Start a local llama-server (127.0.0.1 only), send greedy completions, print the server's own decode timings, then stop it.
python scripts/server_bench.py --server <llama-server.exe> --model <gguf> [--extra "--spec-type draft-mtp ..."] [--n 200]
Add the CUDA toolkit bin folder to PATH first if the build needs its DLLs."""
import argparse, json, shlex, subprocess, sys, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--server", required=True); ap.add_argument("--model", required=True)
ap.add_argument("--extra", default=""); ap.add_argument("--n", type=int, default=200); ap.add_argument("--port", type=int, default=8089)
ap.add_argument("--ctx", type=int, default=4096); ap.add_argument("--runs", type=int, default=3)
a = ap.parse_args()
PROMPTS = ["Chapter 1\n\nThe lighthouse keeper had not spoken to another person in eleven years, and on the morning the stranger arrived he",
           "def is_prime(n):\n    \"\"\"Return True if n is prime.\"\"\"\n",
           "The history of the Roman Empire is usually divided into three periods. The first period began when"]
cmd = [a.server, "-m", a.model, "-ngl", "99", "-fa", "on", "-c", str(a.ctx), "-np", "1", "--host", "127.0.0.1", "--port", str(a.port)] + shlex.split(a.extra)
proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=open("server_stderr.log", "w"))
try:
    for _ in range(240):
        try:
            if json.load(urllib.request.urlopen(f"http://127.0.0.1:{a.port}/health", timeout=2)).get("status") == "ok":
                break
        except Exception:
            time.sleep(2)
    else:
        sys.exit("server did not become healthy")
    rates = []
    for i in range(a.runs):
        body = json.dumps({"prompt": PROMPTS[i % len(PROMPTS)], "n_predict": a.n, "temperature": 0, "cache_prompt": False, "ignore_eos": True}).encode()
        r = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{a.port}/completion", body, {"Content-Type": "application/json"}), timeout=600))
        t = r["timings"]
        extra = {k: t[k] for k in t if "draft" in k}
        rates.append(t["predicted_per_second"])
        print(f"run {i}: {t['predicted_n']} tokens, {t['predicted_per_second']:.1f} tok/s {extra}", flush=True)
    print("median tok/s:", sorted(rates)[len(rates) // 2])
finally:
    proc.terminate()
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        proc.kill()
