"""录音纪要 · 控制面板后端（FastAPI）。"""
import asyncio
import os
import re
from contextlib import asynccontextmanager

from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse

import asr_models
import audio_devices
import batch
import hardware
import llm
import store
import summary
from recorder import Recorder

HERE = os.path.dirname(os.path.abspath(__file__))
REC = Recorder()
GATEWAY_PREFIX = (os.environ.get("GATEWAY_PREFIX", "/app/fn-audiolog") or "").strip().rstrip("/")
SUMMARY_SHARE_PATH = (os.environ.get("AUDIOLOG_SHARE_PATH", "") or "").strip()


def _init_hardware_and_model():
    """启动时探测硬件；首次安装按硬件推荐并自动选定语音模型（只执行一次）。"""
    try:
        hw = hardware.probe(force=True)
        rec = hw.get("recommended") or {}
        s = store.get_settings()
        if not s.get("model_initialized"):
            store.set_settings({
                "asr_backend": rec.get("asr_backend", "qwen"),
                "qwen_size": rec.get("qwen_size", "1.7b"),
                "model_initialized": True,
            })
            batch._log("first-run hardware: %s cores=%s mem=%sGB gpu=%s -> model=%s/%s (%s)" % (
                hw.get("cpu_model"), hw.get("cores"), hw.get("memory_gb"),
                hw.get("gpu_usable"), rec.get("asr_backend"), rec.get("qwen_size"), rec.get("reason")))
        else:
            batch._log("hardware: %s cores=%s mem=%sGB edition=%s cuda=%s free=%sGB" % (
                hw.get("cpu_model"), hw.get("cores"), hw.get("memory_gb"),
                hw.get("edition"), hw.get("gpu_usable"), hw.get("disk_free_gb")))
    except Exception as e:  # noqa: BLE001
        batch._log("hardware init error: %s" % e)


@asynccontextmanager
async def lifespan(app):
    store.cleanup_open_sessions()
    summary.ensure_dirs()
    asyncio.create_task(asyncio.to_thread(_init_hardware_and_model))
    asyncio.create_task(asyncio.to_thread(batch.recover_leftover_wavs))
    task = asyncio.create_task(REC.run())
    batch_task = asyncio.create_task(batch.run())
    summary_task = asyncio.create_task(summary.scheduler_loop())
    try:
        yield
    finally:
        task.cancel()
        batch_task.cancel()
        summary_task.cancel()


app = FastAPI(title="fn-audiolog", lifespan=lifespan)

UI_VERSION = "0.3.0"


@app.middleware("http")
async def _gateway_and_cache(request: Request, call_next):
    """兼容飞牛统一网关前缀（/app/fn-audiolog/...），并禁止页面/接口缓存。"""
    orig = request.scope.get("path") or "/"
    if GATEWAY_PREFIX and (orig == GATEWAY_PREFIX or orig.startswith(GATEWAY_PREFIX + "/")):
        new_path = orig[len(GATEWAY_PREFIX):] or "/"
        request.scope["path"] = new_path
        try:
            request.scope["raw_path"] = new_path.encode()
        except Exception:
            pass
    resp = await call_next(request)
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    resp.headers["Pragma"] = "no-cache"
    resp.headers["Expires"] = "0"
    return resp


# ---------------- 页面 ----------------

@app.get("/")
async def index():
    return FileResponse(os.path.join(HERE, "index.html"),
                        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"})


@app.get("/api/health")
async def health():
    return {"status": "ok", "ui": UI_VERSION, "edition": hardware.EDITION}


# ---------------- 硬件信息 / 麦克风设备 ----------------

@app.get("/api/hardware")
async def hw_info():
    hw = hardware.probe()
    hw["summary_share_path"] = SUMMARY_SHARE_PATH or "/summary"
    return hw


@app.get("/api/mic/devices")
async def mic_devices():
    s = store.get_settings()
    devices = audio_devices.list_usb_devices()
    cur = audio_devices.resolve_device(s.get("mic_device", ""))
    return {
        "devices": devices,
        "selected": s.get("mic_device", ""),
        "resolved": cur["device"] if cur else "",
        "present": cur is not None,
    }


# ---------------- 实时状态 ----------------

@app.get("/api/status")
async def status():
    return REC.status()


# ---------------- 录制控制 ----------------

@app.post("/api/control")
async def control(body: dict = Body(...)):
    action = body.get("action")
    if action == "start":
        REC.override = "on"
        if not REC.recording:
            await REC.start()
    elif action == "stop":
        REC.override = "off"
        if REC.recording:
            await REC.stop()
    elif action == "auto":
        REC.override = None
    else:
        raise HTTPException(400, "未知操作")
    return {"ok": True, "status": REC.status()}


@app.post("/api/schedule")
async def schedule(body: dict = Body(...)):
    mode = body.get("mode", "always")
    if mode not in ("always", "schedule", "off"):
        raise HTTPException(400, "mode 非法")
    days = sorted(set(int(d) for d in body.get("days", []) if 0 <= int(d) <= 6))
    start = str(body.get("start", "09:00"))[:5]
    end = str(body.get("end", "22:00"))[:5]
    if not re.match(r"^\d{2}:\d{2}$", start) or not re.match(r"^\d{2}:\d{2}$", end):
        raise HTTPException(400, "时间格式应为 HH:MM")
    s = store.set_settings({"mode": mode, "days": days, "start": start, "end": end})
    REC.override = None  # 保存计划后回到自动
    return {"ok": True, "settings": s}


# ---------------- 说话人 ----------------

@app.get("/api/speakers")
async def speakers():
    return store.get_speakers()


@app.put("/api/speakers/{slot}")
async def rename_speaker(slot: int, body: dict = Body(...)):
    if slot < 1 or slot > 4:
        raise HTTPException(400, "slot 取值 1~4")
    return store.set_speaker(slot, body.get("name", ""))


# ---------------- 会话 / 搜索 ----------------

@app.get("/api/sessions")
async def sessions(date: str = None, limit: int = 40):
    return store.list_sessions(date, limit)


@app.get("/api/sessions/{session_id}/segments")
async def session_segments(session_id: int):
    return store.session_segments(session_id)


@app.get("/api/search")
async def search(q: str = "", date_from: str = None, date_to: str = None, limit: int = 300,
                 hide_invalid: int = 0):
    return store.search(q.strip(), date_from, date_to, min(limit, 1000), hide_invalid=bool(hide_invalid))


# ---------------- 大模型设置 ----------------

def _mask_key(k):
    if not k:
        return ""
    if len(k) <= 8:
        return "****"
    return k[:4] + "****" + k[-4:]


def _public_settings():
    s = store.get_settings()
    key = s.get("llm_api_key") or ""
    return {
        "llm_base_url": s.get("llm_base_url", ""),
        "llm_model": s.get("llm_model", ""),
        "has_key": bool(key),
        "llm_api_key_masked": _mask_key(key),
        "summary_dir": SUMMARY_SHARE_PATH or "/summary",
        "summary_share_path": SUMMARY_SHARE_PATH or "/summary",
        "summary_auto": bool(s.get("summary_auto", True)),
        "summary_daily_time": s.get("summary_daily_time", "00:10"),
        "asr_backend": s.get("asr_backend", "qwen"),
        "qwen_size": s.get("qwen_size", "1.7b"),
        "mic_device": s.get("mic_device", ""),
    }


@app.get("/api/settings")
async def get_settings():
    return _public_settings()


@app.put("/api/settings")
async def put_settings(body: dict = Body(...)):
    new = {}
    for k in ("llm_base_url", "llm_model", "summary_daily_time"):
        if k in body and body[k] is not None:
            new[k] = str(body[k]).strip()
    if "summary_auto" in body:
        new["summary_auto"] = bool(body["summary_auto"])
    key = str(body.get("llm_api_key") or "").strip()
    if key:
        new["llm_api_key"] = "" if key == "__clear__" else key
    # 语音识别模型配置
    cur = store.get_settings()
    if "asr_backend" in body and body["asr_backend"] is not None:
        v = str(body["asr_backend"]).strip().lower()
        if v not in ("qwen", "sensevoice"):
            raise HTTPException(400, "asr_backend 只能是 qwen 或 sensevoice")
        new["asr_backend"] = v
    if "qwen_size" in body and body["qwen_size"] is not None:
        v = str(body["qwen_size"]).strip().lower()
        if v not in ("1.7b", "0.6b"):
            raise HTTPException(400, "qwen_size 只能是 1.7b 或 0.6b")
        new["qwen_size"] = v
    # 麦克风选择（只支持 USB 麦克风）
    if "mic_device" in body and body["mic_device"] is not None:
        dev = str(body["mic_device"]).strip()
        if dev:
            ok = any(d["device"] == dev for d in audio_devices.list_usb_devices())
            if not ok:
                raise HTTPException(400, "未检测到该 USB 麦克风，请刷新设备列表后重试")
        new["mic_device"] = dev
    eff_backend = new.get("asr_backend", cur.get("asr_backend", "qwen"))
    eff_size = new.get("qwen_size", cur.get("qwen_size", "1.7b"))
    if eff_backend == "qwen" and not asr_models.model_info(eff_size)["installed"]:
        raise HTTPException(400, "模型 Qwen3-ASR-%s 尚未下载，请先点「下载所选模型」" % eff_size.upper())
    if eff_backend == "sensevoice":
        if hardware.EDITION == "cuda":
            raise HTTPException(400, "CUDA 版仅支持 Qwen3-ASR 模型，不能使用 SenseVoice")
        if not asr_models.model_info("sensevoice")["installed"]:
            raise HTTPException(400, "模型 SenseVoiceSmall 尚未下载，请先点「下载所选模型」")
    store.set_settings(new)
    if "mic_device" in new and new["mic_device"] != cur.get("mic_device", ""):
        REC.request_restart()
    return _public_settings()


# ---------------- 语音模型管理 ----------------

@app.get("/api/asr/status")
async def asr_status():
    return asr_models.status()


@app.post("/api/asr/download")
async def asr_download(body: dict = Body(...)):
    size = str(body.get("size") or "").strip().lower()
    if size not in ("1.7b", "0.6b", "sensevoice"):
        raise HTTPException(400, "size 只能是 1.7b、0.6b 或 sensevoice")
    if size == "sensevoice" and hardware.EDITION == "cuda":
        raise HTTPException(400, "CUDA 版不支持 SenseVoice，请下载 Qwen3-ASR 模型")
    if asr_models.model_info(size)["installed"]:
        return {"ok": True, "installed": True, "message": "该模型已安装"}
    try:
        asr_models.start_download(size)
    except RuntimeError as e:
        raise HTTPException(409, str(e))
    return {"ok": True, "started": True, "size": size}


@app.post("/api/llm/test")
async def llm_test(body: dict = Body(default={})):
    cur = summary.get_llm_cfg()
    cfg = {
        "base_url": (body.get("llm_base_url") or cur.get("base_url") or "").strip(),
        "model": (body.get("llm_model") or cur.get("model") or "").strip(),
        "api_key": (body.get("llm_api_key") or cur.get("api_key") or "").strip(),
    }
    try:
        return await asyncio.to_thread(llm.test_connection, cfg)
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": str(e)}


# ---------------- 总结 / 无效消息分类 ----------------

@app.get("/api/summary/status")
async def summary_status():
    return summary.get_status()


async def _run_summary_bg(kind, key, force, reclassify):
    try:
        await summary.run_summary(kind, key, force, reclassify)
    except Exception:  # noqa: BLE001
        pass


@app.post("/api/summary/run")
async def summary_run(body: dict = Body(...)):
    kind = str(body.get("kind") or "daily")
    if kind not in ("daily", "monthly", "yearly"):
        raise HTTPException(400, "kind 只能是 daily / monthly / yearly")
    key = str(body.get("period") or "").strip() or summary.default_period(kind)
    try:
        summary.period_bounds(kind, key)
    except Exception:
        raise HTTPException(400, "周期格式不对：daily 用 YYYY-MM-DD，monthly 用 YYYY-MM，yearly 用 YYYY")
    if summary.get_status().get("running"):
        raise HTTPException(409, "已有总结任务在运行，请稍候")
    cfg = summary.get_llm_cfg()
    if not cfg.get("base_url") or not cfg.get("model"):
        raise HTTPException(400, "请先在「总结」页配置 API 地址和模型")
    force = bool(body.get("force"))
    reclassify = bool(body.get("reclassify"))
    asyncio.create_task(_run_summary_bg(kind, key, force, reclassify))
    return {"ok": True, "kind": kind, "period": key}


@app.get("/api/summaries")
async def summaries(kind: str = None, limit: int = 100):
    return store.list_summaries(kind, min(limit, 500))


@app.get("/api/summaries/{sid}")
async def summary_one(sid: int):
    d = store.get_summary_by_id(sid)
    if not d:
        raise HTTPException(404, "总结不存在")
    return d


@app.get("/api/summaries/{sid}/download")
async def summary_download(sid: int):
    d = store.get_summary_by_id(sid)
    if not d:
        raise HTTPException(404, "总结不存在")
    fname = "%s_%s.md" % (d.get("kind"), d.get("period_key"))
    path = summary.local_path(d.get("kind"), d.get("period_key"))
    if not os.path.exists(path):
        old_path = d.get("path") or ""
        path = old_path if old_path and os.path.exists(old_path) else ""
    if path:
        return FileResponse(path, media_type="text/markdown; charset=utf-8", filename=fname)
    return Response(content=d.get("content") or "", media_type="text/markdown; charset=utf-8",
                    headers={"Content-Disposition": 'attachment; filename="%s"' % fname})


# ---------------- 音频流（支持 Range） ----------------

@app.get("/media/audio/{file_id}")
async def audio(file_id: int, request: Request):
    info = store.get_audio_file(file_id)
    if not info or not os.path.exists(info["path"]):
        raise HTTPException(404, "音频不存在")
    path = info["path"]
    size = os.path.getsize(path)
    ctype = "audio/ogg" if path.endswith(".opus") else "audio/wav"
    rng = request.headers.get("range")
    if rng:
        m = re.match(r"bytes=(\d*)-(\d*)", rng)
        if m:
            start = int(m.group(1) or 0)
            end = int(m.group(2)) if m.group(2) else size - 1
            end = min(end, size - 1)
            length = end - start + 1
            def gen():
                with open(path, "rb") as f:
                    f.seek(start)
                    left = length
                    while left > 0:
                        data = f.read(min(65536, left))
                        if not data:
                            break
                        left -= len(data)
                        yield data
            headers = {
                "Content-Range": "bytes %d-%d/%d" % (start, end, size),
                "Accept-Ranges": "bytes",
                "Content-Length": str(length),
            }
            return StreamingResponse(gen(), status_code=206, media_type=ctype, headers=headers)
    return FileResponse(path, media_type=ctype, headers={"Accept-Ranges": "bytes"})
