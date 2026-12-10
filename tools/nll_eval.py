"""Mean NLL per token of fixed texts via prompt_logprobs, plus decode speed and MTP acceptance.
usage: nll_eval.py PORT MODEL TEXTS_DIR  (one plain-text file per domain, *.txt, about 5k tokens each)"""
import json, sys, time, glob, os, urllib.request, statistics
U, M = f"http://127.0.0.1:{sys.argv[1]}", sys.argv[2]
def post(path, body):
    return json.load(urllib.request.urlopen(urllib.request.Request(U + path, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=600))
def metric(name):
    txt = urllib.request.urlopen(U + "/metrics").read().decode()
    return sum(float(l.split()[-1]) for l in txt.splitlines() if l.startswith(name) and not l.startswith("#"))
res = {}
tot_nll = tot_n = 0
for f in sorted(glob.glob(os.path.join(sys.argv[3], "*.txt"))):
    r = post("/v1/completions", {"model": M, "prompt": open(f).read(), "max_tokens": 1, "prompt_logprobs": 0, "temperature": 0})
    lps = [next(iter(d.values()))["logprob"] for d in r["choices"][0]["prompt_logprobs"][1:] if d]
    nll = -sum(lps) / len(lps); tot_nll += -sum(lps); tot_n += len(lps)
    res[os.path.basename(f)[:-4]] = (round(nll, 4), len(lps))
res["ALL"] = (round(tot_nll / tot_n, 4), tot_n)
print("NLL", json.dumps(res))
prompts = ["Escribe un ensayo de 600 palabras sobre la historia de los sistemas operativos Unix.",
           "Write a detailed explanation, about 600 words, of how TCP congestion control works.",
           "Write a Python module that implements an LRU cache with TTL support, with docstrings and tests."]
a0, d0 = metric("vllm:spec_decode_num_accepted_tokens_total"), metric("vllm:spec_decode_num_draft_tokens_total")
speeds = []
for p in prompts * 2:
    body = {"model": M, "messages": [{"role": "user", "content": p}], "max_tokens": 768, "temperature": 0, "stream": True,
            "chat_template_kwargs": {"enable_thinking": False}, "stream_options": {"include_usage": True}}
    req = urllib.request.Request(U + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time(); first = None; n = 0
    for line in urllib.request.urlopen(req, timeout=600):
        line = line.decode().strip()
        if not line.startswith("data: ") or line == "data: [DONE]": continue
        d = json.loads(line[6:])
        if d.get("choices") and d["choices"][0]["delta"].get("content") and first is None: first = time.time()
        if d.get("usage"): n = d["usage"]["completion_tokens"]
    speeds.append((n - 1) / (time.time() - first))
a1, d1 = metric("vllm:spec_decode_num_accepted_tokens_total"), metric("vllm:spec_decode_num_draft_tokens_total")
print("DECODE tok/s median", round(statistics.median(speeds), 1), [round(s, 1) for s in speeds])
print("MTP acceptance", round((a1 - a0) / max(d1 - d0, 1), 3))
