"""Measure real host RAM bandwidth, NVMe sequential read, and RTX 5070 D2D copy + FP16 GEMM TFLOPS
using the CUDA runtime & cuBLAS DLLs shipped with llama.cpp (no PyTorch download required).
"""
import ctypes
import glob
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN_DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "bin", "llama-b13045")


def measure_ram_bandwidth_gbs() -> dict:
    """Measure multi-threaded host RAM copy bandwidth using numpy arrays (256 MiB x 2 per thread or shared slices)."""
    import numpy as np

    total_bytes = 512 * 1024 * 1024  # 512 MiB (> 96 MiB 5700X3D L3 cache!)
    src = np.ones(total_bytes // 8, dtype=np.uint64)
    dst = np.empty_like(src)
    # Single-thread warmup + 5 reps
    np.copyto(dst, src)
    st_times = []
    for _ in range(5):
        t0 = time.perf_counter()
        np.copyto(dst, src)
        st_times.append(time.perf_counter() - t0)
    # Copy reads 512 MiB + writes 512 MiB = 1024 MiB traffic
    st_gbs = (2 * total_bytes / 1e9) / min(st_times)

    # Multi-thread (8 physical cores)
    n_threads = 8
    chunk = len(src) // n_threads
    slices_s = [src[i * chunk : (i + 1) * chunk] for i in range(n_threads)]
    slices_d = [dst[i * chunk : (i + 1) * chunk] for i in range(n_threads)]

    def worker(i):
        np.copyto(slices_d[i], slices_s[i])

    mt_times = []
    with ThreadPoolExecutor(n_threads) as ex:
        list(ex.map(worker, range(n_threads)))
        for _ in range(8):
            t0 = time.perf_counter()
            list(ex.map(worker, range(n_threads)))
            mt_times.append(time.perf_counter() - t0)
    mt_gbs = (2 * total_bytes / 1e9) / min(mt_times)
    return {
        "ram_copy_1t_gbs": round(st_gbs, 2),
        "ram_copy_8t_gbs": round(mt_gbs, 2),
    }


def measure_gpu(bin_dir: str) -> dict:
    os.add_dll_directory(bin_dir)
    cudart_dlls = glob.glob(os.path.join(bin_dir, "cudart64_*.dll"))
    cublas_dlls = glob.glob(os.path.join(bin_dir, "cublas64_*.dll"))
    if not cudart_dlls or not cublas_dlls:
        raise FileNotFoundError(f"CUDA/cuBLAS DLLs not found in {bin_dir}")

    cudart = ctypes.CDLL(cudart_dlls[0])
    cublas = ctypes.CDLL(cublas_dlls[0])

    # D2D copy bandwidth on 512 MiB buffer
    nbytes = 512 * 1024 * 1024
    d_src = ctypes.c_void_p()
    d_dst = ctypes.c_void_p()
    assert cudart.cudaMalloc(ctypes.byref(d_src), ctypes.c_size_t(nbytes)) == 0
    assert cudart.cudaMalloc(ctypes.byref(d_dst), ctypes.c_size_t(nbytes)) == 0
    cudart.cudaMemset(d_src, 1, ctypes.c_size_t(nbytes))
    cudart.cudaDeviceSynchronize()

    cudaMemcpyDeviceToDevice = 3
    # Warmup
    for _ in range(5):
        cudart.cudaMemcpy(d_dst, d_src, ctypes.c_size_t(nbytes), cudaMemcpyDeviceToDevice)
    cudart.cudaDeviceSynchronize()

    reps = 20
    t0 = time.perf_counter()
    for _ in range(reps):
        cudart.cudaMemcpy(d_dst, d_src, ctypes.c_size_t(nbytes), cudaMemcpyDeviceToDevice)
    cudart.cudaDeviceSynchronize()
    dt = (time.perf_counter() - t0) / reps
    d2d_gbs = (2 * nbytes / 1e9) / dt

    cudart.cudaFree(d_src)
    cudart.cudaFree(d_dst)

    # FP16 Tensor Core GEMM (4096^3 and 8192^3) via cublasGemmEx
    handle = ctypes.c_void_p()
    assert cublas.cublasCreate_v2(ctypes.byref(handle)) == 0
    CUDA_R_16F = 2
    CUBLAS_COMPUTE_32F = 68  # FP32 accumulate with FP16 inputs (Tensor Cores)
    CUBLAS_GEMM_DEFAULT_TENSOR_OP = 99

    gemm_results = {}
    for N, iters in [(4096, 40), (8192, 15)]:
        sz = N * N * 2
        dA, dB, dC = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
        assert cudart.cudaMalloc(ctypes.byref(dA), ctypes.c_size_t(sz)) == 0
        assert cudart.cudaMalloc(ctypes.byref(dB), ctypes.c_size_t(sz)) == 0
        assert cudart.cudaMalloc(ctypes.byref(dC), ctypes.c_size_t(sz)) == 0
        cudart.cudaMemset(dA, 0x3C, ctypes.c_size_t(sz))
        cudart.cudaMemset(dB, 0x3C, ctypes.c_size_t(sz))
        cudart.cudaMemset(dC, 0, ctypes.c_size_t(sz))
        alpha = ctypes.c_float(1.0)
        beta = ctypes.c_float(0.0)

        def run_gemm():
            rc = cublas.cublasGemmEx(
                handle, 0, 0, N, N, N,
                ctypes.byref(alpha),
                dA, CUDA_R_16F, N,
                dB, CUDA_R_16F, N,
                ctypes.byref(beta),
                dC, CUDA_R_16F, N,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP,
            )
            if rc != 0:
                raise RuntimeError(f"cublasGemmEx failed rc={rc}")

        for _ in range(5):
            run_gemm()
        cudart.cudaDeviceSynchronize()

        t0 = time.perf_counter()
        for _ in range(iters):
            run_gemm()
        cudart.cudaDeviceSynchronize()
        dt = (time.perf_counter() - t0) / iters
        tflops = (2.0 * N * N * N / 1e12) / dt
        gemm_results[f"fp16_gemm_{N}_tflops"] = round(tflops, 2)

        cudart.cudaFree(dA)
        cudart.cudaFree(dB)
        cudart.cudaFree(dC)

    cublas.cublasDestroy_v2(handle)

    clocks = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,clocks.gr,clocks.mem,temperature.gpu,power.draw,power.limit",
            "--format=csv,noheader",
        ],
        capture_output=True,
        text=True,
    ).stdout.strip()

    return {
        "gpu_d2d_copy_gbs": round(d2d_gbs, 2),
        **gemm_results,
        "nvidia_smi_post_load": clocks,
    }


if __name__ == "__main__":
    res = {}
    res.update(measure_ram_bandwidth_gbs())
    res.update(measure_gpu(BIN_DIR))
    print(json.dumps(res, indent=2))
