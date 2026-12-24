"""采集与落盘：USB 麦克风 -> arecord(plughw 重采样 16k 单声道) -> wav 分片 -> opus。

只支持 USB 麦克风；设备在 audio_devices 中按 sysfs 枚举，支持热插拔：
设备拔出时结束当前会话并提示，重新插入后自动恢复录音。
"""
import asyncio
import datetime
import json
import os
import subprocess

import numpy as np
import soundfile as sf
from opencc import OpenCC

import audio_devices
import store

WLK_WS = os.environ.get("WLK_WS", "ws://127.0.0.1:8001/asr?language=zh")
LIVE = os.environ.get("AUDIOLOG_LIVE", "0") == "1"   # 实时听写开关（默认关，整段批量转写承担识别）
AUDIO_DIR = os.path.join(store.DATA_DIR, "audio")
SAMPLE_RATE = 16000
BLOCK = 8000                 # 0.5 秒一块（8000 采样 * 2 字节）
CHUNK_SECONDS = int(os.environ.get("AUDIOLOG_CHUNK_SECONDS", "300"))
HOUR_SAMPLES = SAMPLE_RATE * CHUNK_SECONDS   # 分片时长（默认 5 分钟，给离线批量转写用）
_cc = OpenCC("t2s")          # 繁体 -> 简体


def parse_ts(s):
    """'0:00:13.81' -> 13810 (ms)"""
    try:
        h, m, rest = str(s).split(":")
        return int(round((int(h) * 3600 + int(m) * 60 + float(rest)) * 1000))
    except Exception:
        return 0


class Recorder:
    def __init__(self):
        self.recording = False
        self.override = None        # None=按计划 / "on"=手动强制录 / "off"=手动强制停
        self.session_id = None
        self.started = None
        self.samples_sent = 0
        self.audio_files = []       # [{id, start_ms, path}]
        self.sf = None
        self.proc = None            # arecord 子进程
        self.reader_task = None
        self.ws = None
        self.ws_connected = False
        self.ws_base_ms = 0
        self.ws_seen = 0
        self.live_lines = []
        self.live_partial = ""
        self.level = 0.0
        self.error = None
        self.mic_device = ""
        self.mic_present = False
        self._send_ok = 0
        self._send_err = 0
        self._send_last_err = ""
        self._loop = None
        self._restart_requested = False
        self._mic_err_logged = 0.0

    # ---------- 计划判断 ----------
    def should_record(self):
        if self.override == "on":
            return True
        if self.override == "off":
            return False
        s = store.get_settings()
        mode = s.get("mode", "always")
        if mode == "off":
            return False
        if mode == "always":
            return True
        now = datetime.datetime.now()
        days = set(int(d) for d in s.get("days", []))
        try:
            sh, sm = [int(x) for x in str(s.get("start", "09:00")).split(":")]
            eh, em = [int(x) for x in str(s.get("end", "22:00")).split(":")]
        except Exception:
            return False
        cur = now.hour * 60 + now.minute
        start = sh * 60 + sm
        end = eh * 60 + em
        wd = now.weekday()
        if start == end:
            return wd in days
        if start < end:
            return (start <= cur < end) and (wd in days)
        # 跨夜时段，如 22:00 - 06:00
        if cur >= start:
            return wd in days
        if cur < end:
            return ((wd - 1) % 7) in days
        return False

    def request_restart(self):
        """麦克风选择变更后，让主循环重启采集。"""
        self._restart_requested = True

    # ---------- 主循环 ----------
    async def run(self):
        self._loop = asyncio.get_running_loop()
        while True:
            try:
                if self._restart_requested:
                    self._restart_requested = False
                    if self.recording:
                        await self.stop()
                want = self.should_record()
                if want and not self.recording:
                    await self.start()
                elif (not want) and self.recording:
                    await self.stop()
            except Exception as e:  # noqa: BLE001
                self.error = "调度异常: %s" % e
            await asyncio.sleep(1)

    # ---------- 录音生命周期 ----------
    async def start(self):
        if self.recording:
            return
        self.error = None
        sel = store.get_settings().get("mic_device", "")
        dev = audio_devices.resolve_device(sel)
        self.mic_present = dev is not None
        if not dev:
            self.mic_device = ""
            self.error = "未检测到 USB 麦克风，请把 USB 麦克风插到主机后会自动开始录音"
            return
        self.mic_device = dev["device"]
        try:
            proc = await asyncio.create_subprocess_exec(
                "arecord", "-q", "-D", dev["device"], "-f", "S16_LE",
                "-r", str(SAMPLE_RATE), "-c", "1", "-t", "raw", "-",
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        except Exception as e:  # noqa: BLE001
            self.error = "麦克风打开失败: %s" % e
            self.mic_present = False
            return
        # 稍等一下，确认 arecord 没有立刻退出（设备被占用/无权限/不支持）
        await asyncio.sleep(0.3)
        if proc.returncode is not None:
            try:
                err = (await proc.stderr.read()).decode(errors="replace").strip()
            except Exception:
                err = ""
            self.mic_present = False
            self.error = "麦克风打开失败：%s" % (err[-200:] or "arecord 退出")
            try:
                proc.kill()
            except Exception:
                pass
            return

        self.proc = proc
        self.started = datetime.datetime.now()
        self.session_id = store.create_session(self.started)
        self.samples_sent = 0
        self.audio_files = []
        self.live_lines = []
        self.live_partial = ""
        self.ws_seen = 0
        self.ws_base_ms = 0
        self._send_ok = 0
        self._send_err = 0
        self._send_last_err = ""
        self.recording = True
        try:
            self._open_audio_file(0)
        except Exception as e:  # noqa: BLE001
            self.error = "启动采集失败: %s" % e
            await self.stop()
            return
        self.reader_task = asyncio.create_task(self._read_loop(proc))
        if LIVE:
            asyncio.create_task(self._ws_loop())

    async def stop(self, from_reader=False):
        if not self.recording and self.proc is None and self.reader_task is None:
            return
        self.recording = False
        proc = self.proc
        self.proc = None
        if proc is not None:
            try:
                proc.terminate()
            except Exception:
                pass
            try:
                await asyncio.wait_for(proc.wait(), timeout=2)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        rt = self.reader_task
        self.reader_task = None
        if rt is not None and not from_reader:
            rt.cancel()
            try:
                await rt
            except Exception:
                pass
        if self.sf is not None:
            try:
                self.sf.close()
            except Exception:
                pass
            self.sf = None
        # 压缩本会话残留的 wav 分片
        for f in self.audio_files:
            if f["path"].endswith(".wav") and os.path.exists(f["path"]):
                await self._loop.run_in_executor(None, self._compress, f)
        if self.session_id is not None:
            store.end_session(self.session_id)
        self.session_id = None
        self.live_partial = ""
        self.level = 0.0
        self.ws = None
        self.ws_connected = False

    # ---------- 采集读取 ----------
    def _open_audio_file(self, start_ms):
        day = self.started.strftime("%Y%m%d")
        d = os.path.join(AUDIO_DIR, day)
        os.makedirs(d, exist_ok=True)
        idx = len(self.audio_files) + 1
        path = os.path.join(d, "s%d_%d.wav" % (self.session_id, idx))
        self.sf = sf.SoundFile(path, mode="w", samplerate=SAMPLE_RATE, channels=1, subtype="PCM_16")
        fid = store.add_audio_file(self.session_id, path, start_ms)
        self.audio_files.append({"id": fid, "start_ms": start_ms, "path": path})

    def _close_audio_file(self):
        if self.sf is not None:
            try:
                self.sf.close()
            except Exception:
                pass
            self.sf = None

    async def _read_loop(self, proc):
        """读取 arecord 输出的 16k 单声道 S16 原始流。"""
        try:
            while self.recording:
                try:
                    raw = await proc.stdout.readexactly(BLOCK * 2)
                except asyncio.IncompleteReadError as e:
                    if e.partial:
                        pass
                    break
                chunk = np.frombuffer(raw, dtype=np.int16).copy()
                await self._handle_chunk(chunk)
        except asyncio.CancelledError:
            return
        except Exception as e:  # noqa: BLE001
            self.error = "采集异常: %s" % e
        if self.recording:
            # 麦克风被拔出 / arecord 意外退出
            self.mic_present = False
            err = ""
            try:
                err = (await asyncio.wait_for(proc.stderr.read(), timeout=1)).decode(errors="replace").strip()
            except Exception:
                pass
            self.error = "麦克风已断开，等待重新连接…" + ((" " + err[-120:]) if err else "")
            try:
                await self.stop(from_reader=True)
            except Exception:
                pass

    async def _handle_chunk(self, chunk):
        cur = self.audio_files[-1]
        if self.samples_sent * 1000 // SAMPLE_RATE - cur["start_ms"] >= HOUR_SAMPLES * 1000 // SAMPLE_RATE:
            self._close_audio_file()
            # 关闭的分片在后台压缩成 opus，完成后交给离线转写 worker
            asyncio.ensure_future(self._loop.run_in_executor(None, self._compress, cur))
            self._open_audio_file(self.samples_sent * 1000 // SAMPLE_RATE)
        if self.sf is None:
            self._open_audio_file(self.samples_sent * 1000 // SAMPLE_RATE)
        self.sf.write(chunk)
        self.samples_sent += len(chunk)
        a = chunk.astype(np.float32)
        self.level = float(np.sqrt((a * a).mean()) / 32768.0)
        ws = self.ws
        if ws is not None and self.ws_connected:
            try:
                await ws.send(chunk.tobytes())
                self._send_ok += 1
            except Exception as e:  # noqa: BLE001
                self._send_err += 1
                self._send_last_err = "%s: %s" % (type(e).__name__, e)
        if (self.samples_sent // len(chunk)) % 20 == 0:
            try:
                with open(os.path.join(store.DATA_DIR, "logs", "pump.log"), "a") as _f:
                    _f.write("%s samples=%d level=%.4f dev=%s\n" % (
                        datetime.datetime.now().strftime("%H:%M:%S"), self.samples_sent,
                        self.level, self.mic_device))
            except Exception:
                pass

    def _compress(self, f):
        wav = f["path"]
        opus = wav[:-4] + ".opus"
        try:
            r = subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-i", wav,
                 "-c:a", "libopus", "-b:a", "24k", "-application", "voip", opus],
                timeout=900, capture_output=True)
            if r.returncode == 0 and os.path.exists(opus) and os.path.getsize(opus) > 0:
                store.update_audio_file(f["id"], opus, 1)
                f["path"] = opus
                os.remove(wav)
            else:
                self.error = "音频压缩失败: %s" % r.stderr.decode(errors="replace")[-200:]
        except Exception as e:  # noqa: BLE001
            self.error = "音频压缩异常: %s" % e

    # ---------- 听写 WS（可选，默认关闭） ----------
    async def _ws_loop(self):
        import websockets
        while self.recording:
            try:
                async with websockets.connect(WLK_WS, max_size=16 * 1024 * 1024) as ws:
                    self.ws = ws
                    self.ws_connected = True
                    self.ws_seen = 0
                    self.ws_base_ms = self.samples_sent * 1000 // SAMPLE_RATE
                    async for raw in ws:
                        try:
                            self._handle_msg(json.loads(raw))
                        except Exception:  # noqa: BLE001
                            pass
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001
                pass
            finally:
                self.ws_connected = False
                self.ws = None
            if self.recording:
                await asyncio.sleep(2)

    def _handle_msg(self, d):
        if "buffer_transcription" in d:
            self.live_partial = d.get("buffer_transcription") or ""
        lines = d.get("lines")
        if not lines:
            return
        if len(lines) < self.ws_seen:
            self.ws_seen = 0
        if len(lines) > self.ws_seen:
            for ln in lines[self.ws_seen:]:
                self._commit_line(ln)
            self.ws_seen = len(lines)

    def _commit_line(self, ln):
        text = (ln.get("text") or "").strip()
        spk = ln.get("speaker")
        if not text or spk is None or int(spk) <= 0:
            return
        text = _cc.convert(text)
        st = parse_ts(ln.get("start"))
        en = parse_ts(ln.get("end"))
        abs_start = self.ws_base_ms + st
        abs_end = self.ws_base_ms + max(en, st)
        af = None
        for f in self.audio_files:
            if f["start_ms"] <= abs_start:
                af = f
        if af is None:
            af = self.audio_files[0]
        offset = max(0, abs_start - af["start_ms"])
        ts = (self.started + datetime.timedelta(milliseconds=abs_start)).strftime("%Y-%m-%d %H:%M:%S")
        seg_id = store.add_segment(self.session_id, af["id"], abs_start, abs_end,
                                   offset, int(spk), text, ts)
        self.live_lines.append({
            "id": seg_id, "ts": ts[11:], "speaker": int(spk), "text": text,
            "offset_ms": offset, "audio_file_id": af["id"], "abs_start_ms": abs_start,
        })
        if len(self.live_lines) > 200:
            del self.live_lines[:100]

    # ---------- 状态 ----------
    def status(self):
        lines = self.live_lines[-40:]
        if self.session_id:
            try:
                lines = [dict(x, ts=x["ts"][11:]) for x in store.recent_session_segments(self.session_id, 40)]
            except Exception:  # noqa: BLE001
                pass
        # 状态查询时轻量刷新“是否存在 USB 麦克风”（避免频繁访问 sysfs，2 秒节流）
        now = datetime.datetime.now().timestamp()
        if not self.recording:
            if now - getattr(self, "_mic_probe_ts", 0) > 2:
                self._mic_probe_ts = now
                try:
                    self.mic_present = audio_devices.resolve_device(
                        store.get_settings().get("mic_device", "")) is not None
                except Exception:
                    pass
        return {
            "recording": self.recording,
            "override": self.override,
            "session_id": self.session_id,
            "ws_connected": self.ws_connected,
            "live_enabled": LIVE,
            "level": round(self.level, 4),
            "send_ok": self._send_ok,
            "send_err": self._send_err,
            "send_last_err": self._send_last_err,
            "partial": self.live_partial,
            "lines": lines,
            "error": self.error,
            "mic_device": self.mic_device,
            "mic_present": self.mic_present,
            "settings": {k: v for k, v in store.get_settings().items()
                         if k in store.SCHEDULE_KEYS or k == "mic_device"},
            "in_window": self.should_record(),
            "speakers": store.get_speakers(),
            "now": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
