#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Run the same chat prompts through a local llama-server (127.0.0.1 only) and save answers with speed, greedy decoding.
python scripts/prompt_compare.py --server <llama-server.exe> --model <gguf> --out <file.json> [--extra "--spec-type draft-mtp ..."]"""
import argparse, json, shlex, subprocess, sys, time, urllib.request

PROMPTS = [
    ("math", "A shop sells pens at 3 for $2.40 and notebooks at $1.75 each. Maya buys 9 pens and 4 notebooks and pays with a $50 bill. How much change does she get? Show the steps."),
    ("logic", "Three friends, Ana, Ben and Cleo, each own exactly one pet: a cat, a dog or a fish. Ana does not own the dog. The cat owner is not Ben. Cleo owns the fish or the dog. Who owns which pet? Explain briefly."),
    ("code", "Write a Python function merge_intervals(intervals) that merges overlapping [start, end] intervals and returns them sorted. Include two short test asserts."),
    ("debug", "This function should return the average of a list but crashes on empty input and gives wrong results for ints in Python 2 style division. Fix it and explain in two sentences:\n\ndef avg(xs):\n    return sum(xs) / len(xs)"),
    ("summary", "Summarise in two sentences: Photosynthesis is the process by which plants, algae and some bacteria convert light energy into chemical energy stored in glucose. It takes place mainly in chloroplasts, where chlorophyll absorbs light, water is split to release oxygen, and carbon dioxide is fixed into sugars through the Calvin cycle. The oxygen released supports most life on Earth."),
    ("json", "Return ONLY valid JSON with keys name, year, field for the scientist who proposed the theory of general relativity."),
    ("facts", "Explain the difference between TCP and UDP and give one real use case for each."),
    ("creative", "Write a six-line poem about a lighthouse keeper who learns to write code."),
]
ap = argparse.ArgumentParser()
ap.add_argument("--server", required=True); ap.add_argument("--model", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--extra", default=""); ap.add_argument("--port", type=int, default=8090); ap.add_argument("--max-tokens", type=int, default=350)
a = ap.parse_args()
cmd = [a.server, "-m", a.model, "-ngl", "99", "-fa", "on", "-c", "4096", "-np", "1", "--host", "127.0.0.1", "--port", str(a.port)] + shlex.split(a.extra)
proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=open("server_stderr2.log", "w"))
results = []
try:
    for _ in range(240):
        try:
            if json.load(urllib.request.urlopen(f"http://127.0.0.1:{a.port}/health", timeout=2)).get("status") == "ok":
                break
        except Exception:
            time.sleep(2)
    else:
        sys.exit("server did not become healthy")
    for key, prompt in PROMPTS:
        body = json.dumps({"messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": a.max_tokens,
                           "chat_template_kwargs": {"enable_thinking": False}}).encode()
        r = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{a.port}/v1/chat/completions", body, {"Content-Type": "application/json"}), timeout=600))
        t = r.get("timings", {})
        results.append({"id": key, "prompt": prompt, "answer": r["choices"][0]["message"]["content"], "tokens": t.get("predicted_n"), "tok_per_s": t.get("predicted_per_second")})
        print(f"{key}: {t.get('predicted_n')} tokens at {t.get('predicted_per_second', 0):.1f} tok/s", flush=True)
finally:
    proc.terminate()
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        proc.kill()
json.dump(results, open(a.out, "w"), indent=1, ensure_ascii=False)
