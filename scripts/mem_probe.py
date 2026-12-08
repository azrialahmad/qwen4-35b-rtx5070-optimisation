"""Print total memory (RAM private working set + GPU VRAM) in bytes for llama-server.exe."""
import subprocess
import sys


def get_ram_bytes(proc_name: str = "llama-server.exe", prop: str = "PrivateMemorySize64") -> int:
    pat = proc_name.replace(".exe", "")
    ps = (
        f"(Get-Process -Name '{pat}' -ErrorAction SilentlyContinue "
        f"| Measure-Object -Property {prop} -Sum).Sum"
    )
    out = subprocess.run(
        ["powershell", "-NoProfile", "-Command", ps],
        capture_output=True,
        text=True,
        timeout=15,
    ).stdout.strip()
    return int(out) if out.isdigit() else 0


def get_vram_bytes(proc_name: str = "llama-server.exe") -> int:
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=15,
        ).stdout.strip()
        return int(out.splitlines()[0].strip()) * 1024 * 1024
    except Exception:
        return 0


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "llama-server.exe"
    mode = sys.argv[2] if len(sys.argv) > 2 else "total"
    ram = get_ram_bytes(name)
    vram = get_vram_bytes(name)
    if mode == "ram":
        print(ram)
    elif mode == "vram":
        print(vram)
    elif mode == "detail":
        print(f"RAM={ram / 2**30:.2f}GiB VRAM={vram / 2**30:.2f}GiB TOTAL={(ram + vram) / 2**30:.2f}GiB")
    else:
        print(ram + vram)
