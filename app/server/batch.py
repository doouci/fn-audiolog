"""离线批量转写 worker：对已经压缩完成的音频分片做整段转写。

默认后端 qwen：Qwen3-ASR-1.7B（OpenVINO INT8，纯 CPU）按能量 VAD 断句整段识别，
再调用离线 Sortformer 做说话人分离并按时间重叠贴标签，写入 segments 表。
备选后端 sensevoice：沿用 WLK 的 `wlk transcribe --diarization`（SenseVoice）。

两个后端都在独立子进程中运行，跑完即释放模型内存（Qwen 峰值约 7GB）。
"""
import asyncio
import datetime
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

import asr_models
import hardware
import store

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_ROOT = os.environ.get("AUDIOLOG_MODEL_ROOT", "/root/.cache")
QWEN_TIMEOUT = int(os.environ.get("AUDIOLOG_QWEN_TIMEOUT", "900"))
DIAR_TIMEOUT = int(os.environ.get("AUDIOLOG_DIAR_TIMEOUT", "900"))
WLK_TIMEOUT = int(os.environ.get("AUDIOLOG_WLK_TIMEOUT", "1200"))
MAX_TRIES = 3

_cc = None
_tries = {}
_missing_log = {}


def asr_config():
    """每次转写时读配置：后台改完模型，下一片分片即生效。返回 (backend, size, model_dir)。"""
    s = store.get_settings()
    backend = str(s.get("asr_backend") or os.environ.get("AUDIOLOG_ASR_BACKEND") or "qwen").strip().lower()
    if backend not in ("qwen", "sensevoice"):
        backend = "qwen"
    size = str(s.get("qwen_size") or os.environ.get("AUDIOLOG_QWEN_SIZE") or "1.7b").strip().lower()
    if size not in ("1.7b", "0.6b"):
        size = "1.7b"
    sub = "qwen3-asr-%s-cuda" if hardware.EDITION == "cuda" else "qwen3-asr-%s-int8"
    model_dir = os.path.join(MODEL_ROOT, sub % size)
    return backend, size, model_dir


def _log(msg):
    try:
        d = os.path.join(store.DATA_DIR, "logs")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "batch.log"), "a", encoding="utf-8") as f:
            f.write("%s %s\n" % (datetime.datetime.now().strftime("%m-%d %H:%M:%S"), msg))
    except Exception:
        pass


def _t2s():
    global _cc
    if _cc is None:
        from opencc import OpenCC
        _cc = OpenCC("t2s")
    return _cc


def recover_leftover_wavs():
    """启动时把上次异常中断遗留的 wav 分片压成 opus，交给批量转写（避免丢录音）。"""
    for info in store.uncompressed_files():
        p = info.get("path") or ""
        if not p.endswith(".wav") or not os.path.exists(p):
            continue
        opus = p[:-4] + ".opus"
        try:
            r = subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-i", p,
                 "-c:a", "libopus", "-b:a", "24k", "-application", "voip", opus],
                capture_output=True, timeout=1800)
            if r.returncode == 0 and os.path.exists(opus) and os.path.getsize(opus) > 0:
                store.update_audio_file(info["id"], opus, 1)
                try:
                    os.remove(p)
                except Exception:
                    pass
            else:
                store.mark_transcribed(info["id"])
        except Exception:
            pass


def parse_ts(s):
    """'0:03:09.09' -> 189090 (ms)"""
    try:
        h, m, rest = str(s).split(":")
        return int(round((int(h) * 3600 + int(m) * 60 + float(rest)) * 1000))
    except Exception:
        return 0


async def _run(cmd, timeout, tag):
    """跑子进程，返回 (returncode, stderr_tail)；超时杀进程返回 (-9, 'timeout')。"""
    proc = await asyncio.create_subprocess_exec(
        *cmd, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE)
    try:
        _, err = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        try:
            proc.kill()
        except Exception:
            pass
        _log("%s timeout after %ss" % (tag, timeout))
        return -9, "timeout"
    tail = (err or b"").decode(errors="replace")[-600:]
    return proc.returncode, tail


def _qwen_model_ready(model_dir):
    if not os.path.isdir(model_dir):
        return False
    if hardware.EDITION == "cuda":
        try:
            has_safet = any(fn.endswith(".safetensors") for fn in os.listdir(model_dir))
        except Exception:
            has_safet = False
        return os.path.exists(os.path.join(model_dir, "config.json")) and has_safet
    return os.path.exists(os.path.join(model_dir, "audio_encoder_model.xml"))


async def _qwen_transcribe(path, file_id, size, model_dir):
    """Qwen3-ASR 转写，返回 [{start_ms, end_ms, text}] 或 None（失败）。"""
    if not _qwen_model_ready(model_dir):
        _log("qwen model missing: %s (f%d)" % (model_dir, file_id))
        return None
    script = "qwen_cuda.py" if hardware.EDITION == "cuda" else "qwen_ov.py"
    fd, out = tempfile.mkstemp(prefix="qwen_%d_" % file_id, suffix=".json")
    os.close(fd)
    try:
        cmd = [sys.executable, os.path.join(HERE, script),
               "--audio", path, "--out", out,
               "--model-dir", model_dir, "--model-size", size]
        rc, tail = await _run(cmd, QWEN_TIMEOUT, "qwen f%d" % file_id)
        if rc != 0 or not os.path.exists(out) or os.path.getsize(out) == 0:
            _log("qwen fail f%d rc=%s tail=%s" % (file_id, rc, tail.replace("\n", " ")[-300:]))
            return None
        with open(out, encoding="utf-8") as f:
            d = json.load(f)
        segs = []
        for s in d.get("segments") or []:
            text = (s.get("text") or "").strip()
            if not text:
                continue
            segs.append({"start_ms": int(round(float(s.get("start", 0)) * 1000)),
                         "end_ms": int(round(float(s.get("end", 0)) * 1000)),
                         "text": text, "speaker": 1})
        _log("qwen(%s,%s) ok f%d segs=%d dur=%s elapsed=%s rtf=%s" % (
            size, hardware.EDITION, file_id, len(segs), d.get("duration"), d.get("elapsed"), d.get("rtf")))
        return segs
    except Exception as e:  # noqa: BLE001
        _log("qwen exception f%d: %s" % (file_id, e))
        return None
    finally:
        try:
            os.remove(out)
        except Exception:
            pass


async def _diarize(path, file_id):
    """离线 Sortformer 说话人分离，返回 [{start, end, speaker}]（秒）；失败返回 []。"""
    fd, out = tempfile.mkstemp(prefix="diar_%d_" % file_id, suffix=".json")
    os.close(fd)
    try:
        cmd = [sys.executable, os.path.join(HERE, "diarize.py"), "--audio", path, "--out", out]
        rc, tail = await _run(cmd, DIAR_TIMEOUT, "diar f%d" % file_id)
        if rc != 0 or not os.path.exists(out) or os.path.getsize(out) == 0:
            _log("diar fail f%d rc=%s tail=%s" % (file_id, rc, tail.replace("\n", " ")[-300:]))
            return []
        with open(out, encoding="utf-8") as f:
            d = json.load(f)
        turns = d.get("turns") or []
        _log("diar ok f%d turns=%d" % (file_id, len(turns)))
        return turns
    except Exception as e:  # noqa: BLE001
        _log("diar exception f%d: %s" % (file_id, e))
        return []
    finally:
        try:
            os.remove(out)
        except Exception:
            pass


def assign_speakers(segs, turns):
    """按时间重叠把说话人标签贴到转写段上：取重叠最长的 turn；无重叠默认 1。"""
    for s in segs:
        ss, se = s["start_ms"] / 1000.0, s["end_ms"] / 1000.0
        best_ov, best_spk = 0.0, 1
        for t in turns or []:
            ov = min(se, t["end"]) - max(ss, t["start"])
            if ov > best_ov:
                best_ov, best_spk = ov, int(t.get("speaker") or 1)
        s["speaker"] = max(1, min(4, best_spk))


async def _wlk_transcribe(path, file_id):
    """备选后端：WLK 离线 SenseVoice + diarization。返回 [{start_ms,end_ms,text,speaker}] 或 None。"""
    out = path + ".json"
    cmd = ["wlk", "transcribe", "--backend", "funasr", "--language", "zh",
           "--diarization", "--format", "verbose_json", "-o", out, path]
    rc, tail = await _run(cmd, WLK_TIMEOUT, "wlk f%d" % file_id)
    if rc != 0 or not os.path.exists(out):
        _log("wlk fail f%d rc=%s" % (file_id, rc))
        return None
    try:
        with open(out, encoding="utf-8") as f:
            d = json.load(f)
    except Exception:
        _log("wlk bad json f%d" % file_id)
        return None
    segs = []
    for s in d.get("segments") or []:
        text = (s.get("text") or "").strip()
        if not text:
            continue
        st = parse_ts(s.get("start"))
        en = parse_ts(s.get("end"))
        try:
            spk = int(s.get("speaker") or 1)
        except Exception:
            spk = 1
        segs.append({"start_ms": st, "end_ms": max(en, st), "text": text,
                     "speaker": max(1, min(4, spk))})
    try:
        os.remove(out)
    except Exception:
        pass
    return segs


async def transcribe_one(file_id):
    info = store.get_audio_file(file_id)
    if not info:
        return
    path = info.get("path") or ""
    if not path.endswith(".opus") or not os.path.exists(path):
        store.mark_transcribed(file_id)
        return
    session = store.get_session(info["session_id"])
    if not session:
        store.mark_transcribed(file_id)
        return

    segs = None
    backend, size, model_dir = asr_config()
    # 模型未下载时先跳过该分片（保持待转写状态），等用户下载完成后再自动补转
    if backend == "qwen" and not _qwen_model_ready(model_dir):
        now = time.time()
        if now - _missing_log.get("qwen:%s" % size, 0) > 120:
            _missing_log["qwen:%s" % size] = now
            _log("model qwen3-asr-%s not installed, waiting for download (f%d kept pending)" % (size, file_id))
        return
    if backend == "sensevoice" and not asr_models.model_info("sensevoice")["installed"]:
        now = time.time()
        if now - _missing_log.get("sv", 0) > 120:
            _missing_log["sv"] = now
            _log("model sensevoice not installed, waiting for download (f%d kept pending)" % file_id)
        return
    if backend == "qwen":
        segs = await _qwen_transcribe(path, file_id, size, model_dir)
        if segs is not None:
            turns = await _diarize(path, file_id)
            assign_speakers(segs, turns)
        else:
            _log("qwen failed f%d, fallback to SenseVoice" % file_id)
    if segs is None and shutil.which("wlk"):
        segs = await _wlk_transcribe(path, file_id)
    if segs is None:
        n = _tries.get(file_id, 0) + 1
        _tries[file_id] = n
        if n >= MAX_TRIES:
            _log("f%d failed %d times, give up" % (file_id, n))
            store.mark_transcribed(file_id)
        return

    base_dt = datetime.datetime.strptime(session["started_at"], "%Y-%m-%d %H:%M:%S")
    base_ms = info.get("start_ms") or 0
    conv = _t2s()
    rows = []
    for s in segs:
        text = conv.convert((s.get("text") or "").strip())
        if not text:
            continue
        st = max(0, int(s["start_ms"]))
        en = max(st, int(s["end_ms"]))
        abs_start = base_ms + st
        ts = (base_dt + datetime.timedelta(milliseconds=abs_start)).strftime("%Y-%m-%d %H:%M:%S")
        rows.append({
            "abs_start_ms": abs_start, "abs_end_ms": base_ms + en,
            "offset_ms": st, "speaker": int(s.get("speaker") or 1), "text": text, "ts": ts,
        })
    store.replace_file_segments(file_id, info["session_id"], rows)
    store.mark_transcribed(file_id)
    _tries.pop(file_id, None)
    _log("stored f%d rows=%d" % (file_id, len(rows)))


async def run():
    b, sz, md = asr_config()
    _log("batch worker started, backend=%s size=%s model_dir=%s edition=%s" % (b, sz, md, hardware.EDITION))
    while True:
        try:
            for fid in store.files_pending_transcribe():
                await transcribe_one(fid)
        except Exception as e:  # noqa: BLE001
            _log("batch worker error: %s" % e)
        await asyncio.sleep(15)
