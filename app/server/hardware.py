"""硬件探测与语音模型推荐（CPU / 内存 / CUDA GPU / 磁盘）。"""
import os
import re
import shutil
import subprocess
import threading
import time

_RAW_EDITION = os.environ.get("AUDIOLOG_EDITION", "cpu").strip().lower()
# 安装向导 runtime_mode 直接作为环境变量传入：runc=CPU 通用版，nvidia=CUDA 加速版
EDITION = "cuda" if _RAW_EDITION in ("cuda", "nvidia", "gpu") else "cpu"

_lock = threading.Lock()
_cache = {"ts": 0.0, "data": None}
_CACHE_SECONDS = 30


def _read(path, default=""):
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    except Exception:
        return default


def _cpu_model():
    txt = _read("/proc/cpuinfo")
    m = re.search(r"model name\s*:\s*(.+)", txt)
    return (m.group(1).strip() if m else "未知 CPU")


def _cpu_flags():
    txt = _read("/proc/cpuinfo")
    m = re.search(r"^flags\s*:\s*(.+)$", txt, re.M)
    return set((m.group(1).split() if m else []))


def _mem_total_gb():
    txt = _read("/proc/meminfo")
    m = re.search(r"MemTotal:\s*(\d+)", txt)
    total = int(m.group(1)) / 1024.0 / 1024.0 if m else 0.0
    # cgroup 限制（若容器被限制内存则取较小值）
    for p in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        v = _read(p).strip()
        if v and v != "max":
            try:
                lim = int(v) / 1024.0 / 1024.0 / 1024.0
                if 0 < lim < total:
                    total = lim
            except Exception:
                pass
    return round(total, 1)


def _disk_free_gb(path="/data"):
    try:
        return round(shutil.disk_usage(path).free / (1024.0 ** 3), 1)
    except Exception:
        return 0.0


def _nvidia_gpus():
    """有 nvidia-smi 且能列出显卡时返回 [{name, mem_mb}]。"""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    try:
        r = subprocess.run(
            [exe, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, timeout=5)
        if r.returncode != 0:
            return []
        gpus = []
        for line in r.stdout.decode(errors="replace").splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) >= 2:
                try:
                    mem = int(float(parts[1]))
                except Exception:
                    mem = 0
                gpus.append({"name": parts[0], "mem_mb": mem})
        return gpus
    except Exception:
        return []


def probe(force=False):
    with _lock:
        now = time.time()
        if not force and _cache["data"] and now - _cache["ts"] < _CACHE_SECONDS:
            return dict(_cache["data"])
    flags = _cpu_flags()
    mem = _mem_total_gb()
    cores = os.cpu_count() or 1
    gpus = _nvidia_gpus()
    vram_mb = max([g["mem_mb"] for g in gpus], default=0)
    gpu_usable = bool(gpus) and EDITION == "cuda"
    data = {
        "edition": EDITION,
        "cpu_model": _cpu_model(),
        "cores": cores,
        "avx2": "avx2" in flags,
        "memory_gb": mem,
        "disk_free_gb": _disk_free_gb(),
        "gpus": gpus,
        "vram_mb": vram_mb,
        "gpu_available": bool(gpus),
        "gpu_usable": gpu_usable,
        "cuda": gpu_usable,
    }
    data["recommended"] = recommend(data)
    data["min_ok"] = bool(data["avx2"] and cores >= 4 and mem >= 7.5)
    data["warnings"] = warnings_for(data)
    with _lock:
        _cache["ts"] = time.time()
        _cache["data"] = data
    return dict(data)


def warnings_for(hw):
    w = []
    if not hw.get("avx2"):
        w.append("CPU 不支持 AVX2，转写会非常慢或无法运行，建议使用支持 AVX2 的 x86 设备")
    if hw.get("cores", 0) < 4:
        w.append("CPU 核心数少于 4，转写速度可能跟不上录音")
    if hw.get("memory_gb", 0) < 7.5:
        w.append("内存不足 8GB，建议仅使用 SenseVoice 或升级内存")
    if hw.get("disk_free_gb", 0) < 20:
        w.append("可用磁盘空间不足 20GB，下载模型或长时间录音可能失败")
    if hw.get("edition") == "cuda":
        if not hw.get("gpu_usable"):
            w.append("当前为 CUDA 版本但未检测到可用的 NVIDIA GPU（需驱动与 nvidia-container-toolkit），将回退为 CPU 转写（很慢），建议改用 CPU 版")
        elif hw.get("vram_mb", 0) < 3800:
            w.append("NVIDIA 显卡显存不足 4GB（%dMB），显卡加速可能显存不足，建议改用 CPU 版 0.6B 模型" % hw.get("vram_mb", 0))
    return w


def recommend(hw=None):
    """根据硬件给出推荐模型：{asr_backend, qwen_size, reason}。"""
    hw = hw or probe()
    mem = hw.get("memory_gb", 0)
    cores = hw.get("cores", 1)
    # 有可用 CUDA 显卡
    if hw.get("edition") == "cuda" and hw.get("gpu_usable"):
        vram = hw.get("vram_mb", 0)
        if vram >= 7500:
            return {"asr_backend": "qwen", "qwen_size": "1.7b",
                    "reason": "检测到 NVIDIA CUDA 显卡（显存 %dMB），推荐 Qwen3-ASR-1.7B（GPU 加速）" % vram}
        if vram >= 3800:
            return {"asr_backend": "qwen", "qwen_size": "0.6b",
                    "reason": "NVIDIA CUDA 显卡显存 %dMB，推荐 Qwen3-ASR-0.6B（GPU 加速）" % vram}
        return {"asr_backend": "qwen", "qwen_size": "0.6b",
                "reason": "NVIDIA CUDA 显卡显存较小（%dMB），建议 0.6B 或改用 CPU 版" % vram}
    # 纯 CPU
    if not hw.get("avx2"):
        return {"asr_backend": "sensevoice", "qwen_size": "0.6b",
                "reason": "CPU 不支持 AVX2，推荐 SenseVoiceSmall（轻量兜底）"}
    if mem >= 15 and cores >= 6:
        return {"asr_backend": "qwen", "qwen_size": "1.7b",
                "reason": "内存 %.1fGB、%d 核 CPU，推荐 Qwen3-ASR-1.7B（精度最高，峰值约 7GB 内存）" % (mem, cores)}
    if mem >= 7.5 and cores >= 4:
        return {"asr_backend": "qwen", "qwen_size": "0.6b",
                "reason": "内存 %.1fGB、%d 核 CPU，推荐 Qwen3-ASR-0.6B（更省内存，速度更快）" % (mem, cores)}
    return {"asr_backend": "sensevoice", "qwen_size": "0.6b",
            "reason": "硬件配置较低（%.1fGB 内存 / %d 核），推荐 SenseVoiceSmall" % (mem, cores)}
