"""语音识别模型的本地检测与下载管理（Qwen3-ASR OpenVINO INT8 量化版）。"""
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

import store

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_ROOT = os.environ.get("AUDIOLOG_MODEL_ROOT", "/root/.cache")
MIRROR = os.environ.get("AUDIOLOG_HF_MIRROR", "https://hf-mirror.com")
MODELSCOPE = "https://www.modelscope.cn/models"
_RAW_EDITION = os.environ.get("AUDIOLOG_EDITION", "cpu").strip().lower()
EDITION = "cuda" if _RAW_EDITION in ("cuda", "nvidia", "gpu") else "cpu"

COMMON_FILES = [
    "audio_encoder_model.bin", "audio_encoder_model.xml",
    "thinker_embeddings_model.bin", "thinker_embeddings_model.xml",
    "vocab.json", "tokenizer_config.json", "chat_template.json",
    "config.json", "merges.txt", "preprocessor_config.json",
]
MODELS = {
    "1.7b": {
        "label": "Qwen3-ASR-1.7B",
        "repo": "dseditor/Qwen3-ASR-1.7B-INT8_OpenVINO",
        "files": COMMON_FILES + [
            "prompt_template.json",
            "decoder_prefill_kv_model.bin", "decoder_prefill_kv_model.xml",
            "decoder_kv_model.bin", "decoder_kv_model.xml",
        ],
        "bytes": 4_400_000_000,
    },
    "0.6b": {
        "label": "Qwen3-ASR-0.6B",
        "repo": "dseditor/Qwen3-ASR-0.6B-INT8_ASYM-OpenVINO",
        "files": COMMON_FILES + ["decoder_model.bin", "decoder_model.xml"],
        "bytes": 1_290_000_000,
    },
}

# CUDA 版：使用官方 HF 格式权重（qwen-asr / transformers 后端，bf16/fp16 由 GPU 决定），优先从 modelscope 下载
CUDA_COMMON = ["config.json", "chat_template.json", "generation_config.json", "merges.txt",
               "preprocessor_config.json", "tokenizer_config.json", "vocab.json"]
CUDA_MODELS = {
    "1.7b": {
        "label": "Qwen3-ASR-1.7B (CUDA)",
        "repo": "Qwen/Qwen3-ASR-1.7B",
        "files": CUDA_COMMON + ["model.safetensors.index.json",
                                "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"],
        "bytes": 4_700_000_000,
        "source": "modelscope",
    },
    "0.6b": {
        "label": "Qwen3-ASR-0.6B (CUDA)",
        "repo": "Qwen/Qwen3-ASR-0.6B",
        "files": CUDA_COMMON + ["model.safetensors"],
        "bytes": 1_880_000_000,
        "source": "modelscope",
    },
}


def _models():
    return CUDA_MODELS if EDITION == "cuda" else MODELS


_lock = threading.Lock()
STATE = {
    "running": False, "size": "", "message": "", "error": "",
    "done_files": 0, "total_files": 0, "done_bytes": 0, "total_bytes": 0,
    "current": "", "started_at": "", "finished_at": "",
}


def dir_for(size):
    if EDITION == "cuda":
        return os.path.join(MODEL_ROOT, "qwen3-asr-%s-cuda" % size)
    return os.path.join(MODEL_ROOT, "qwen3-asr-%s-int8" % size)


def _dir_bytes(d):
    total = 0
    try:
        for name in os.listdir(d):
            p = os.path.join(d, name)
            if os.path.isfile(p):
                total += os.path.getsize(p)
    except Exception:
        pass
    return total


def model_info(size):
    if size == "sensevoice":
        paths = [
            os.path.join(MODEL_ROOT, "modelscope", "hub", "models", "iic", "SenseVoiceSmall"),
            os.path.join(MODEL_ROOT, "modelscope", "hub", "iic", "SenseVoiceSmall"),
        ]
        installed = False
        total = 0
        for p in paths:
            if os.path.isdir(p):
                installed = True
                real = os.path.realpath(p)
                try:
                    for root, _dirs, files in os.walk(real):
                        for fn in files:
                            total += os.path.getsize(os.path.join(root, fn))
                except Exception:
                    pass
                break
        return {"installed": installed, "missing": [], "bytes": total,
                "label": "SenseVoiceSmall", "dir": paths[0]}
    meta = _models().get(size)
    if not meta:
        return {"installed": False, "missing": [], "bytes": 0, "label": size}
    d = dir_for(size)
    missing = []
    for f in meta["files"]:
        p = os.path.join(d, f)
        if not os.path.isfile(p) or os.path.getsize(p) <= 0:
            missing.append(f)
    if EDITION != "cuda":
        mel = os.path.join(d, "mel_filters.npy")
        if not os.path.isfile(mel) or os.path.getsize(mel) <= 0:
            missing.append("mel_filters.npy")
    return {"installed": len(missing) == 0, "missing": missing, "bytes": _dir_bytes(d),
            "label": meta["label"], "dir": d}


def _sensevoice_installed():
    return model_info("sensevoice")["installed"]


def get_state():
    with _lock:
        st = dict(STATE)
    if st.get("running") and st.get("total_bytes"):
        st["percent"] = round(min(99.0, st["done_bytes"] * 100.0 / st["total_bytes"]), 1)
    elif not st.get("running") and st.get("error") == "" and st.get("finished_at"):
        st["percent"] = 100.0
    else:
        st["percent"] = 0.0
    return st


def status():
    s = store.get_settings()
    return {
        "edition": EDITION,
        "settings": {"asr_backend": s.get("asr_backend", "qwen"), "qwen_size": s.get("qwen_size", "1.7b")},
        "models": {
            "1.7b": model_info("1.7b"),
            "0.6b": model_info("0.6b"),
            "sensevoice": model_info("sensevoice"),
        },
        "download": get_state(),
    }


def _set(**kw):
    with _lock:
        STATE.update(kw)


def _urls_for(meta, f):
    urls = []
    if meta.get("source") == "modelscope":
        urls.append("%s/%s/resolve/master/%s" % (MODELSCOPE, meta["repo"], f))
        urls.append("%s/%s/resolve/main/%s" % (MIRROR, meta["repo"], f))
    else:
        urls.append("%s/%s/resolve/main/%s" % (MIRROR, meta["repo"], f))
    return urls


def _download_file(urls, dest, size):
    if isinstance(urls, str):
        urls = [urls]
    tmp = dest + ".part"
    last_err = None
    for attempt in range(3):
        for url in urls:
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (fn-audiolog)"})
                with urllib.request.urlopen(req, timeout=60) as r:
                    with open(tmp, "wb") as f:
                        while True:
                            buf = r.read(1024 * 1024)
                            if not buf:
                                break
                            f.write(buf)
                            with _lock:
                                STATE["done_bytes"] += len(buf)
                os.replace(tmp, dest)
                return True
            except urllib.error.HTTPError as e:
                last_err = "HTTP %s (%s)" % (e.code, url.split("/")[2])
                if e.code == 404:
                    continue
            except Exception as e:  # noqa: BLE001
                last_err = "%s: %s (%s)" % (type(e).__name__, e, url.split("/")[2])
        time.sleep(2 + attempt * 2)
    try:
        if os.path.exists(tmp):
            os.remove(tmp)
    except Exception:
        pass
    raise RuntimeError("下载失败 %s (%s)" % (os.path.basename(dest), last_err))


def _worker_sensevoice():
    """通过 modelscope 下载 SenseVoiceSmall（funasr/wlk 使用同一缓存目录）。"""
    env = dict(os.environ)
    env["MODELSCOPE_CACHE"] = os.path.join(MODEL_ROOT, "modelscope")
    _set(total_files=1, done_files=0, total_bytes=900_000_000, done_bytes=0,
         message="下载 SenseVoiceSmall…", current="iic/SenseVoiceSmall")
    code = ("from modelscope import snapshot_download\n"
            "p = snapshot_download('iic/SenseVoiceSmall')\n"
            "print('DOWNLOADED', p)\n")
    try:
        r = subprocess.run([sys.executable, "-c", code], capture_output=True,
                           timeout=1800, env=env)
        if r.returncode != 0:
            tail = (r.stderr or b"").decode(errors="replace")[-300:]
            raise RuntimeError("下载失败: %s" % tail)
        info = model_info("sensevoice")
        if not info["installed"]:
            raise RuntimeError("下载完成但未找到 SenseVoiceSmall 模型目录")
        _set(running=False, message="下载完成", error="",
             finished_at=time.strftime("%Y-%m-%d %H:%M:%S"),
             total_bytes=info["bytes"] or 900_000_000,
             done_bytes=info["bytes"] or 900_000_000, done_files=1)
    except Exception as e:  # noqa: BLE001
        _set(running=False, error=str(e), message="下载失败", current="",
             finished_at=time.strftime("%Y-%m-%d %H:%M:%S"))


def _worker(size):
    if size == "sensevoice":
        _worker_sensevoice()
        return
    meta = _models()[size]
    d = dir_for(size)
    try:
        os.makedirs(d, exist_ok=True)
        files = meta["files"]
        _set(total_files=len(files), done_files=0, total_bytes=meta["bytes"])
        done_bytes = 0
        for i, f in enumerate(files):
            dest = os.path.join(d, f)
            _set(message="下载 %s（%d/%d）" % (f, i + 1, len(files)), current=f)
            if os.path.isfile(dest) and os.path.getsize(dest) > 0:
                done_bytes += os.path.getsize(dest)
                with _lock:
                    STATE["done_bytes"] = done_bytes
                    STATE["done_files"] = i + 1
                continue
            _download_file(_urls_for(meta, f), dest, size)
            with _lock:
                STATE["done_files"] = i + 1
            done_bytes += os.path.getsize(dest)
        if EDITION != "cuda":
            # mel 滤波器（模型目录没有就从镜像内置文件拷贝）
            mel = os.path.join(d, "mel_filters.npy")
            if not os.path.isfile(mel):
                src = os.path.join(HERE, "mel_filters.npy")
                if os.path.isfile(src):
                    shutil.copyfile(src, mel)
            # 0.6b 仓库没有 prompt_template.json，清掉可能存在的 404 残留
            pt = os.path.join(d, "prompt_template.json")
            if size == "0.6b" and os.path.isfile(pt) and os.path.getsize(pt) < 100:
                try:
                    os.remove(pt)
                except Exception:
                    pass
        for root, dirs, fs in os.walk(d):
            for name in dirs + fs:
                try:
                    os.chmod(os.path.join(root, name), 0o755 if name in dirs else 0o644)
                except Exception:
                    pass
        info = model_info(size)
        if not info["installed"]:
            raise RuntimeError("文件不完整，缺少：%s" % ", ".join(info["missing"]))
        _set(running=False, message="下载完成", error="",
             finished_at=time.strftime("%Y-%m-%d %H:%M:%S"), total_bytes=info["bytes"],
             done_bytes=info["bytes"])
    except Exception as e:  # noqa: BLE001
        _set(running=False, error=str(e), message="下载失败", current="",
             finished_at=time.strftime("%Y-%m-%d %H:%M:%S"))


def start_download(size):
    models = _models()
    if EDITION == "cuda" and size == "sensevoice":
        raise ValueError("CUDA 版不支持 SenseVoice，请使用 Qwen3-ASR 模型")
    if size not in models and size != "sensevoice":
        raise ValueError("不支持的模型：%s" % size)
    total_files = 1 if size == "sensevoice" else len(models[size]["files"])
    total_bytes = 900_000_000 if size == "sensevoice" else models[size]["bytes"]
    with _lock:
        if STATE["running"]:
            raise RuntimeError("已有下载任务在进行：%s" % STATE.get("size"))
        STATE.update(running=True, size=size, message="准备下载…", error="", current="",
                     done_files=0, total_files=total_files, done_bytes=0,
                     total_bytes=total_bytes, started_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                     finished_at="")
    t = threading.Thread(target=_worker, args=(size,), daemon=True)
    t.start()
    return True
