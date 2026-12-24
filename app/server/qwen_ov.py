"""Qwen3-ASR（OpenVINO INT8, 纯 CPU）整段转写模块。

作为独立子进程运行（由 batch.py 调用），跑完即释放约 7GB 内存。

用法:
  python qwen_asr.py --audio /data/audio/x.opus --out /tmp/x.qwen.json
输出 JSON:
  {"segments": [{"start": 1.2, "end": 5.4, "text": "..."}], "duration": 300.0,
   "elapsed": 78.5, "rtf": 0.26, "model": "1.7b"}
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_MODEL = os.environ.get("AUDIOLOG_QWEN_MODEL", "/root/.cache/qwen3-asr-1.7b-int8")

_LANG_NAMES = {
    "zh": "Chinese", "en": "English", "yue": "Cantonese", "ja": "Japanese",
    "ko": "Korean", "fr": "French", "de": "German", "es": "Spanish",
}

# 语气词/单字噪声段过滤（避免大量"嗯。"入库）
_FILLERS = set("嗯啊哦呃额唔噢唉诶欸喔呀嘛哈嘿唔")


def load_audio(path, sr=16000):
    p = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-f", "s16le", "-ac", "1", "-ar", str(sr), "-"],
        capture_output=True, check=True,
    )
    return np.frombuffer(p.stdout, dtype=np.int16).astype(np.float32) / 32768.0


def segment_speech(x, sr=16000, frame=0.03, gap=1.2, min_len=1.0, max_len=24.0, pad=0.2):
    """能量 VAD 断句：合并短停顿（默认 1.2s）、过滤过短段、超长切分。返回 [(start_s, end_s)]。"""
    w = int(sr * frame)
    n = len(x) // w
    if n == 0:
        return []
    rms = np.sqrt((x[: n * w].reshape(n, w) ** 2).mean(axis=1) + 1e-12)
    noise = float(np.percentile(rms, 20))
    peak = float(np.percentile(rms, 99))
    thr = max(noise * 2.2, 0.0012, peak * 0.05)
    active = rms > thr
    gap_f = int(gap / frame)
    regions = []
    i = 0
    while i < n:
        if active[i]:
            j = i
            while j + 1 < n:
                if active[j + 1]:
                    j += 1
                    continue
                k = j + 1
                while k <= min(n - 1, j + gap_f) and not active[k]:
                    k += 1
                if k <= min(n - 1, j + gap_f) and active[k]:
                    j = k
                else:
                    break
            regions.append([i * frame, (j + 1) * frame])
            i = j + 1
        else:
            i += 1
    out = []
    for s, e in regions:
        s = max(0.0, s - pad)
        e = min(len(x) / sr, e + pad)
        if e - s < min_len:
            continue
        if e - s > max_len:
            cur = s
            while cur < e:
                nxt = min(e, cur + max_len)
                if e - nxt < 2.0:
                    nxt = e
                out.append((cur, nxt))
                cur = nxt
        else:
            out.append((s, e))
    return out


def is_filler(text):
    core = "".join(ch for ch in (text or "") if ch not in "，。！？、…,.!?~～ 　\n\r\"'“”‘’()（）")
    if not core:
        return True
    return len(core) <= 4 and all(ch in _FILLERS for ch in core)


class QwenASR:
    def __init__(self, model_dir, model_size="1.7b"):
        import openvino as ov
        from qwen_processor import LightProcessor, _HANN_WINDOW, _N_FFT, _load_mel_filters

        self.ov = ov
        self.model_dir = Path(model_dir)
        self.model_size = model_size
        self._hann = _HANN_WINDOW
        self._nfft = _N_FFT
        self.proc = LightProcessor(self.model_dir)
        self.filters = _load_mel_filters(self.model_dir)
        cfg = {"PERFORMANCE_HINT": "LATENCY", "ENABLE_HYPER_THREADING": "YES"}
        core = ov.Core()
        md = self.model_dir
        self.enc = core.compile_model(str(md / "audio_encoder_model.xml"), "CPU", cfg)
        self.emb = core.compile_model(str(md / "thinker_embeddings_model.xml"), "CPU", cfg)
        if model_size == "1.7b" and (md / "decoder_prefill_kv_model.xml").exists():
            self.kv = core.compile_model(str(md / "decoder_kv_model.xml"), "CPU", cfg)
            self.pref_req = core.compile_model(str(md / "decoder_prefill_kv_model.xml"), "CPU", cfg).create_infer_request()
            self.dec_req = None
            self.use_kv = True
        else:
            self.use_kv = False
            self.dec_req = core.compile_model(str(md / "decoder_model.xml"), "CPU", cfg).create_infer_request()
            self.kv = None

    def _mel(self, audio, n_frames):
        a = np.pad(audio.astype(np.float32), self._nfft // 2, mode="reflect")
        fr = np.lib.stride_tricks.sliding_window_view(a, self._nfft)[::160]
        if len(fr) < n_frames:
            fr = np.pad(fr, ((0, n_frames - len(fr)), (0, 0)), mode="reflect")
        fr = fr[:n_frames].astype(np.float32) * self._hann
        p = np.abs(np.fft.rfft(fr, axis=1)).astype(np.float32) ** 2
        lm = np.log10(np.maximum(self.filters @ p.T, 1e-10))
        lm = np.maximum(lm, lm.max() - 8.0)
        lm = (lm + 4.0) / 4.0
        return lm.astype(np.float32)

    def transcribe_clip(self, clip, lang="Chinese"):
        # 帧数按 100 对齐（模型 reshape 约束），token 数 = 帧数/100*13 由编码器输出决定
        n_frames = max(200, min(3000, int(np.ceil(len(clip) / 160 / 100.0)) * 100))
        mel = self._mel(clip, n_frames)
        inp = mel if self.use_kv else mel[None]
        ae = list(self.enc({"mel": inp}).values())[0]
        n_audio = int(ae.shape[1])
        suffix = self.proc._suffix_ids + self.proc._language_suffix_ids.get(lang, [])
        ids = np.array(self.proc._prefix_ids + [self.proc.pad_id] * n_audio + suffix, dtype=np.int64)[None, :]
        te = list(self.emb({"input_ids": ids}).values())[0]
        combined = te.copy()
        combined[0, ids[0] == self.proc.pad_id] = ae[0]
        seq_len = combined.shape[1]
        pos = np.arange(seq_len, dtype=np.int64)[None, :]
        eos, eot = self.proc.eos_id, self.proc.eot_id
        gen = []
        if self.use_kv:
            out = self.pref_req.infer({"input_embeds": combined, "position_ids": pos})
            vals = list(out.values())
            logits, pk, pv = vals[0], vals[1], vals[2]
            nxt = int(np.argmax(logits[0, -1, :]))
            cur = seq_len
            kv_req = self.kv.create_infer_request()
            while nxt not in (eos, eot) and len(gen) < 300:
                gen.append(nxt)
                e = list(self.emb({"input_ids": np.array([[nxt]], dtype=np.int64)}).values())[0]
                out = kv_req.infer({"new_embed": e, "new_pos": np.array([[cur]], dtype=np.int64),
                                    "past_keys": pk, "past_values": pv})
                vals = list(out.values())
                logits, pk, pv = vals[0], vals[1], vals[2]
                nxt = int(np.argmax(logits[0, -1, :]))
                cur += 1
        else:
            self.dec_req.reset_state()
            out = self.dec_req.infer({0: combined, "position_ids": pos})
            logits = list(out.values())[0]
            nxt = int(np.argmax(logits[0, -1, :]))
            cur = seq_len
            while nxt not in (eos, eot) and len(gen) < 300:
                gen.append(nxt)
                e = list(self.emb({"input_ids": np.array([[nxt]], dtype=np.int64)}).values())[0]
                out = self.dec_req.infer({0: e, "position_ids": np.array([[cur]], dtype=np.int64)})
                logits = list(out.values())[0]
                nxt = int(np.argmax(logits[0, -1, :]))
                cur += 1
        raw = self.proc.decode(gen)
        if "<asr_text>" in raw:
            raw = raw.split("<asr_text>", 1)[1]
        return raw.strip()

    def transcribe_file(self, path, language="zh"):
        x = load_audio(path)
        dur = len(x) / 16000.0
        segs = segment_speech(x)
        lang = _LANG_NAMES.get(language, language)
        out = []
        for (s, e) in segs:
            clip = x[int(s * 16000): int(e * 16000)]
            if len(clip) < 1600:
                continue
            try:
                text = self.transcribe_clip(clip, lang)
            except Exception as ex:  # noqa: BLE001
                print("qwen clip error %.1f-%.1f: %s" % (s, e, ex), file=sys.stderr, flush=True)
                continue
            if not text or is_filler(text):
                continue
            out.append({"start": round(float(s), 2), "end": round(float(e), 2), "text": text})
        return out, dur


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--language", default="zh")
    ap.add_argument("--model-dir", default=DEFAULT_MODEL)
    ap.add_argument("--model-size", default=os.environ.get("AUDIOLOG_QWEN_SIZE", "1.7b"))
    args = ap.parse_args()

    t0 = time.time()
    eng = QwenASR(args.model_dir, args.model_size)
    segs, dur = eng.transcribe_file(args.audio, args.language)
    elapsed = time.time() - t0
    result = {"segments": segs, "duration": round(dur, 2), "elapsed": round(elapsed, 1),
              "rtf": round(elapsed / dur, 3) if dur else None, "model": args.model_size}
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    print("qwen ok: %d segs, %.1fs audio in %.1fs (rtf %.3f)" % (
        len(segs), dur, elapsed, result["rtf"] or 0), flush=True)


if __name__ == "__main__":
    main()
