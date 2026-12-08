"""Generate a paired Strata profile JSON and bench.py config JSON from a base Strata profile."""
import copy
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_PROFILE = os.path.join(ROOT, r"bin\strata\strata-qwen4-35b-a3b-ud-iq4_xs.json")
PROFILE_DIR = os.path.join(ROOT, r"configs\strata-profiles")
CFG_DIR = os.path.join(ROOT, "configs")
os.makedirs(PROFILE_DIR, exist_ok=True)


def set_arg(args: list, flag: str, val=None):
    out = []
    i = 0
    while i < len(args):
        if args[i] == flag:
            i += 2 if (val is not None and i + 1 < len(args) and not str(args[i + 1]).startswith("--")) else 1
            continue
        out.append(args[i])
        i += 1
    out.append(flag)
    if val is not None:
        out.append(str(val))
    return out


def make_experiment(name: str, base_profile: str = BASE_PROFILE, arg_updates: dict = None, flags_add: list = None,
                    cfg_updates: dict = None, extra_body_updates: dict = None):
    prof = json.load(open(base_profile, encoding="utf-8"))
    args = list(prof["args"])
    for k, v in (arg_updates or {}).items():
        args = set_arg(args, k, v)
    for f in (flags_add or []):
        if f not in args:
            args.append(f)
    prof["args"] = args
    prof["args_written"] = list(args)
    for k, v in (cfg_updates or {}).items():
        prof[k] = v

    prof_path = os.path.join(PROFILE_DIR, f"{name}.json")
    with open(prof_path, "w", encoding="utf-8") as f:
        json.dump(prof, f, indent=1)

    extra_body = {"chat_template_kwargs": {"enable_thinking": False}}
    if extra_body_updates:
        extra_body.update(extra_body_updates)

    bench_cfg = {
        "name": name,
        "base_url": "http://127.0.0.1:8080",
        "model": "qwen4-35b-a3b-ud-iq4_xs",
        "launch": [
            os.path.join(ROOT, r"bin\strata\python\python.exe"),
            os.path.join(ROOT, r"bin\strata\serve\server.py"),
            "--engine", "strata",
            "--config", prof_path,
            "--host", "127.0.0.1",
            "--port", "8080",
            "--shutdown-timeout", "30",
            "--offline",
        ],
        "stop": [
            "powershell", "-NoProfile", "-Command",
            "Get-Process -Name 'strata*','python*' -ErrorAction SilentlyContinue | Where-Object { $_.Path -like '*\\bin\\strata\\*' -or $_.Path -like '*\\AppData\\Local\\Strata\\*' } | Stop-Process -Force",
        ],
        "health_timeout_s": 300,
        "concurrency": 1,
        "prefill_lengths": [4096],
        "extra_body": extra_body,
        "temperature": 0.6,
        "memory": {
            "cap_gib": 48,
            "probe": ["uv", "run", "scripts/mem_probe.py", "strata*", "total"],
            "interval_s": 3,
        },
        "require_ac": True,
    }
    cfg_path = os.path.join(CFG_DIR, f"{name}.json")
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(bench_cfg, f, indent=2)
    print(f"wrote {cfg_path}")


if __name__ == "__main__":
    # Round 1: VRAM & KV expert-cache levers
    make_experiment("s00-ctl-stock")
    make_experiment("s01-vram-res256", arg_updates={"--vram-reserve-mib": "256"})
    make_experiment("s02-kv-grow", flags_add=["--kv-grow"])
    make_experiment("s03-kv-fp8", arg_updates={"--kv": "fp8"})
    make_experiment("s04-kv-k8v4", arg_updates={"--kv": "k8v4"})
