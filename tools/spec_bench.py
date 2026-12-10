"""Decode tok/s (after the first token) per domain, 512 output tokens, two sampling modes, plus draft acceptance.
usage: spec_bench.py PORT MODEL"""
import json, sys, time, urllib.request, statistics
U, M = f"http://127.0.0.1:{sys.argv[1]}", sys.argv[2]
P = {
 "math": "A train leaves at 14:10 at 84 km/h; a second leaves the same station at 15:00 at 112 km/h on the same track. When and where does the second catch the first? Show every step.",
 "json": "Return a JSON array of 12 objects for fictional servers with fields name, ip, os, cpu_cores, ram_gb, disks (array of objects with device and size_gb), tags (array). Only JSON.",
 "refactor": "Refactor this Go function into smaller functions with error wrapping and table-driven tests:\n\nfunc load(p string) (map[string]int, error) {\n f, err := os.Open(p)\n if err != nil { return nil, err }\n defer f.Close()\n m := map[string]int{}\n s := bufio.NewScanner(f)\n for s.Scan() {\n  parts := strings.Split(s.Text(), \"=\")\n  if len(parts) != 2 { continue }\n  n, err := strconv.Atoi(strings.TrimSpace(parts[1]))\n  if err != nil { return nil, err }\n  m[strings.TrimSpace(parts[0])] = n\n }\n return m, s.Err()\n}",
 "codegen": "Write a Python module that implements an LRU cache with TTL support, thread safety, and a decorator, with docstrings.",
 "prose": "Write a short story of about 500 words about a lighthouse keeper who finds a radio that receives tomorrow's weather.",
}
MODES = {"chat": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}, "greedy": {"temperature": 0}}
def metric(name):
    txt = urllib.request.urlopen(U + "/metrics").read().decode()
    return sum(float(l.split()[-1]) for l in txt.splitlines() if l.startswith(name) and not l.startswith("#"))
def run(prompt, samp):
    body = {"model": M, "messages": [{"role": "user", "content": prompt}], "max_tokens": 512, "stream": True, "ignore_eos": True,
            "chat_template_kwargs": {"enable_thinking": False}, "stream_options": {"include_usage": True}, **samp}
    req = urllib.request.Request(U + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    first = None; n = 0
    for line in urllib.request.urlopen(req, timeout=600):
        line = line.decode().strip()
        if not line.startswith("data: ") or line == "data: [DONE]": continue
        d = json.loads(line[6:])
        if d.get("choices") and (d["choices"][0]["delta"].get("content") or d["choices"][0]["delta"].get("reasoning")) and first is None: first = time.time()
        if d.get("usage"): n = d["usage"]["completion_tokens"]
    return (n - 1) / (time.time() - first)
run(P["math"], MODES["greedy"])  # warm-up
out = {}
for mode, samp in MODES.items():
    a0, d0 = metric("vllm:spec_decode_num_accepted_tokens_total"), metric("vllm:spec_decode_num_drafts_total")
    row = {k: round(statistics.median([run(p, samp) for _ in range(2)]), 1) for k, p in P.items()}
    a1, d1 = metric("vllm:spec_decode_num_accepted_tokens_total"), metric("vllm:spec_decode_num_drafts_total")
    row["MEAN"] = round(statistics.mean(row.values()), 1)
    row["accepted_per_step"] = round((a1 - a0) / max(d1 - d0, 1), 2)
    out[mode] = row
print(json.dumps(out))
