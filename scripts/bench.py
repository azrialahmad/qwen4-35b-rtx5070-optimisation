"""Windows-ready engine-agnostic hill-climb benchmark (adapted from inference-optimisation skill).
Always counts tokens from server usage stats, never from streamed chunks.
Supports llama-server.exe clean launch/stop, Windows AC check, and RAM+VRAM peak watchdog.

Usage:
  uv run scripts/bench.py run configs/NAME.json [--long N] [--skip-cN] [--reps 6]
  uv run scripts/bench.py show [ledger.jsonl]
"""
import ctypes
import json
import os
import random
import statistics
import string
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

PROMPTS = [  # fixed panel: acceptance and speed depend on content, never randomise
    "Write a Python implementation of an LRU cache with O(1) get and put, with docstrings and tests.",
    "Explain, step by step, how TCP congestion control works, including slow start and fast recovery.",
    "Write a short story (about 600 words) about a lighthouse keeper who finds a message in a bottle.",
    "Compare B-trees and LSM-trees for a write-heavy database workload. Use a table and give a recommendation.",
    "Write a bash script that backs up a directory to a timestamped tar.gz and keeps only the last 7 backups.",
    "Summarise the causes and consequences of the 1929 stock market crash in five paragraphs.",
]
WORDS = (
    "river stone paper cloud engine garden silver market winter orange signal harbor violet "
    "candle forest mirror thunder copper meadow lantern"
).split()


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class Server:
    def __init__(self, cfg):
        self.cfg = cfg
        self.base = cfg.get("base_url", "http://127.0.0.1:8080").rstrip("/")

    def get(self, path, timeout=5):
        with urllib.request.urlopen(self.base + path, timeout=timeout) as r:
            return json.loads(r.read() or b"{}")

    def healthy(self):
        try:
            return bool(self.get("/v1/models").get("data"))
        except Exception:
            return False

    def chat(self, prompt, max_tokens, temperature=None, timeout=1800):
        body = {
            "model": self.cfg["model"],
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
            "temperature": self.cfg.get("temperature", 0.6) if temperature is None else temperature,
        }
        body.update(self.cfg.get("extra_body", {}))
        req = urllib.request.Request(
            self.base + "/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        t0 = time.monotonic()
        t_first = None
        text = []
        usage = {}
        timings = {}
        with urllib.request.urlopen(req, timeout=timeout) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                ev = json.loads(data)
                if ev.get("usage"):
                    usage = ev["usage"]
                if ev.get("timings"):
                    timings = ev["timings"]
                for ch in ev.get("choices") or []:
                    d = ch.get("delta") or {}
                    piece = (d.get("content") or "") + (d.get("reasoning_content") or d.get("reasoning") or "")
                    if piece:
                        if t_first is None:
                            t_first = time.monotonic()
                        text.append(piece)
        t_end = time.monotonic()
        ct, pt = usage.get("completion_tokens"), usage.get("prompt_tokens")
        if t_first is None:
            t_first = t_end
        decode = (ct - 1) / (t_end - t_first) if ct and ct > 1 and t_end > t_first else None
        return {
            "ttft": t_first - t0,
            "decode": decode,
            "completion_tokens": ct,
            "prompt_tokens": pt,
            "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "timings": timings,
            "wall": t_end - t0,
            "t0": t0,
            "t_end": t_end,
            "text": "".join(text),
        }


def looping(text, n=8, thresh=0.5):
    w = text.split()
    grams = [tuple(w[i : i + n]) for i in range(max(0, len(w) - n))]
    return len(grams) > 50 and 1 - len(set(grams)) / len(grams) > thresh


def document(tokens, seed, needles=3):
    rng = random.Random(seed)
    n_words = int(tokens / 1.6)
    words = [rng.choice(WORDS) for _ in range(n_words)]
    codes = ["".join(rng.choices(string.ascii_uppercase + string.digits, k=8)) for _ in range(needles)]
    for i, c in enumerate(codes):
        pos = int(n_words * (i + 1) / (needles + 1))
        words.insert(pos, f". The secret code number {i + 1} is {c}. ")
    head = f"[doc {seed}-{time.time_ns()}] "
    q = "\n\nList every secret code number and its value that appears in the document above. Answer only with the codes."
    return head + " ".join(words) + q, codes


def on_ac():
    if sys.platform == "win32":
        class SYSTEM_POWER_STATUS(ctypes.Structure):
            _fields_ = [
                ("ACLineStatus", ctypes.c_byte),
                ("BatteryFlag", ctypes.c_byte),
                ("BatteryLifePercent", ctypes.c_byte),
                ("SystemStatusFlag", ctypes.c_byte),
                ("BatteryLifeTime", ctypes.c_ulong),
                ("BatteryFullLifeTime", ctypes.c_ulong),
            ]

        s = SYSTEM_POWER_STATUS()
        if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s)):
            return s.ACLineStatus != 0  # 1=AC, 255=unknown (desktop)
        return True
    return True


def stop_llama_servers():
    """Gracefully stop llama-server.exe processes and wait for VRAM release."""
    subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-Command",
            "Get-Process -Name 'llama-server' -ErrorAction SilentlyContinue | ForEach-Object { $_.CloseMainWindow() | Out-Null; if (-not $_.WaitForExit(5000)) { Stop-Process -Id $_.Id -Force } }",
        ],
        capture_output=True,
    )
    time.sleep(2)


class MemWatch(threading.Thread):
    def __init__(self, mcfg, on_trip):
        super().__init__(daemon=True)
        self.mcfg, self.on_trip, self.peak, self.tripped = mcfg, on_trip, 0, False
        self.stop_ev = threading.Event()

    def run(self):
        cap = self.mcfg.get("cap_gib", 1e9) * 2**30
        while not self.stop_ev.wait(self.mcfg.get("interval_s", 3)):
            try:
                out = subprocess.run(self.mcfg["probe"], capture_output=True, text=True, timeout=30).stdout.strip()
                b = int(out or 0)
            except Exception:
                continue
            self.peak = max(self.peak, b)
            if b > cap and not self.tripped:
                self.tripped = True
                log(f"MEMORY CAP EXCEEDED: {b / 2**30:.1f} GiB > {cap / 2**30:.1f} GiB")
                self.on_trip()


def run(cfg_path, long_ctx=None, skip_cn=False, reps=6):
    cfg = json.load(open(cfg_path))
    srv = Server(cfg)
    res = {"name": cfg["name"], "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    flags = []
    if cfg.get("require_ac") and not on_ac():
        sys.exit("refusing to run on battery (require_ac)")

    proc = None
    log_fp = None

    def stop_server():
        nonlocal proc
        if cfg.get("stop"):
            subprocess.run(cfg["stop"], capture_output=True)
        elif proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
            proc = None
        else:
            stop_llama_servers()

    watch = MemWatch(cfg["memory"], stop_server) if cfg.get("memory", {}).get("probe") else None
    if cfg.get("launch"):
        stop_llama_servers()
        t0 = time.monotonic()
        os.makedirs("logs", exist_ok=True)
        log_fp = open(f"logs/{cfg['name']}.log", "w", encoding="utf-8", errors="replace")
        proc = subprocess.Popen(
            cfg["launch"],
            stdout=log_fp,
            stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0,
        )
        if watch:
            watch.start()
        deadline = t0 + cfg.get("health_timeout_s", 300)
        while not srv.healthy():
            if proc.poll() is not None:
                res.update(ok=False, error=f"server exited early rc={proc.returncode}")
                return finish(res, flags, watch, log_fp)
            if time.monotonic() > deadline or (watch and watch.tripped):
                res.update(ok=False, error="server did not become healthy")
                stop_server()
                return finish(res, flags, watch, log_fp)
            time.sleep(1)
        res["startup_s"] = round(time.monotonic() - t0, 1)
        log("healthy after", res["startup_s"], "s")
    else:
        if not srv.healthy():
            sys.exit("server not reachable and no launch command given")
        if watch:
            watch.start()

    try:
        srv.chat("Say hello.", 16)  # warm-up (not measured)
        r = srv.chat("Reply with the single word: ready", 8)
        res["ttft_short_ms"] = round(r["ttft"] * 1000, 1)

        c1 = []
        srv_tps = []
        draft_n_tot = 0
        draft_acc_tot = 0
        for i in range(reps):
            # Unique prefix defeats prefix cache across reps
            prompt = f"[run-{i}-{time.time_ns()}] " + PROMPTS[i % len(PROMPTS)]
            r = srv.chat(prompt, 512)
            if r["decode"]:
                c1.append(round(r["decode"], 2))
            t = r.get("timings") or {}
            if t.get("predicted_per_second"):
                srv_tps.append(round(t["predicted_per_second"], 2))
            if t.get("draft_n"):
                draft_n_tot += t["draft_n"]
                draft_acc_tot += t.get("draft_n_accepted", 0)
            if looping(r["text"]):
                flags.append("LOOP")
        res["c1_decode"] = round(statistics.median(c1), 2) if c1 else None
        res["c1_all"] = c1
        if srv_tps:
            res["c1_server_tps"] = round(statistics.median(srv_tps), 2)
        if draft_n_tot > 0:
            res["mtp_accept_rate"] = round(draft_acc_tot / draft_n_tot, 3)
        log("c1 median", res["c1_decode"], c1, f"(mtp_acc={res.get('mtp_accept_rate', '-')})")

        n = int(cfg.get("concurrency", 1))
        if n > 1 and not skip_cn:
            with ThreadPoolExecutor(n) as ex:
                rs = list(ex.map(lambda i: srv.chat(f"[cn-{i}-{time.time_ns()}] " + PROMPTS[i % len(PROMPTS)], 512), range(n)))
            toks = sum((x["completion_tokens"] or 0) for x in rs)
            wall = max(x["t_end"] for x in rs) - min(x["t0"] for x in rs)
            res[f"c{n}_aggregate"] = round(toks / wall, 2)
            res[f"c{n}_per_stream"] = [round(x["decode"] or 0, 2) for x in rs]
            log(f"c{n} aggregate", res[f"c{n}_aggregate"])

        for L in cfg.get("prefill_lengths", [4096]):
            prompt, _ = document(L, seed=L)
            r = srv.chat(prompt, 1, temperature=0.0)
            res[f"prefill_{L}"] = round(r["prompt_tokens"] / r["ttft"], 1) if r["prompt_tokens"] else None
            res[f"prefill_{L}_tokens"] = r["prompt_tokens"]
            log(f"prefill ~{L}", res[f"prefill_{L}"], "tok/s over", r["prompt_tokens"], "tokens")

        if long_ctx:
            prompt, codes = document(long_ctx, seed=7)
            r = srv.chat(prompt, 256, temperature=0.0)
            res["long"] = {
                "prompt_tokens": r["prompt_tokens"],
                "ttft_s": round(r["ttft"], 1),
                "prefill": round(r["prompt_tokens"] / r["ttft"], 1) if r["prompt_tokens"] else None,
                "decode": r["decode"] and round(r["decode"], 2),
                "retrieval": f"{sum(c in r['text'] for c in codes)}/{len(codes)}",
            }
            log("long", res["long"])
        res["ok"] = True
    except Exception as e:
        res.update(ok=False, error=repr(e))
        flags.append("REQ_FAIL")
    return finish(res, flags, watch, log_fp)


def finish(res, flags, watch, log_fp=None):
    if watch:
        watch.stop_ev.set()
        res["mem_peak_gib"] = round(watch.peak / 2**30, 2)
        if watch.tripped:
            flags.append("MEM_CAP")
            res["ok"] = False
    if not on_ac():
        flags.append("ON_BATTERY")
        res["ok"] = False
    res["flags"] = sorted(set(flags))
    with open("ledger.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(res) + "\n")
    if log_fp:
        log_fp.close()
    print(json.dumps(res, indent=1))
    return res


def show(path="ledger.jsonl"):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    agg = sorted({k for d in rows for k in d if k.startswith("c") and k.endswith("_aggregate")})
    pre = sorted({k for d in rows for k in d if k.startswith("prefill_") and k[8:].isdigit()}, key=lambda k: int(k[8:]))
    keys = ["c1_decode", *agg, *pre, "ttft_short_ms", "startup_s", "mem_peak_gib", "mtp_accept_rate"]
    print("name".ljust(24) + "".join(k[:13].rjust(14) for k in keys) + "  flags")
    for d in rows:
        print(
            d["name"][:24].ljust(24)
            + "".join(str(d.get(k, "-"))[:13].rjust(14) for k in keys)
            + "  "
            + ",".join(d.get("flags", []))
        )


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a or a[0] not in ("run", "show"):
        sys.exit(__doc__)
    if a[0] == "show":
        show(*(a[1:2]))
    else:
        opt = lambda k, d=None: a[a.index(k) + 1] if k in a else d
        run(
            a[1],
            long_ctx=int(opt("--long")) if opt("--long") else None,
            skip_cn="--skip-cN" in a,
            reps=int(opt("--reps", 6)),
        )
