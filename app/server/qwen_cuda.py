"""Qwen3-ASR NVIDIA CUDA 版整段转写（qwen-asr 官方包 + transformers 后端，可选 bf16/fp16）。

作为独立子进程运行（由 batch.py 在 CUDA 版镜像里调用），跑完即释放显存。
模型目录需包含 HF 格式的 Qwen3-ASR-1.7B / 0.6B 权重（config.json + *.safetensors）。

用法:
  python qwen_cuda.py --audio /data/audio/x.opus --out /tmp/x.qwen.json \
      --model-dir /root/.cache/qwen3-asr-1.7b-cuda --model-size 1.7b
输出 JSON 与 CPU 版一致：{"segments":[{"start":..,"end":..,"text":..}], ...}
"""
import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from qwen_ov import load_audio, segment_speech, is_filler

_LANG_NAMES = {
    "zh": "Chinese", "en": "English", "yue": "Cantonese", "ja": "Japanese",
    "ko": "Korean", "fr": "French", "de": "German", "es": "Spanish",
}


class QwenCUDA:
    def __init__(self, model_dir, model_size="1.7b"):
        import torch
        from qwen_asr import Qwen3ASRModel

        self.torch = torch
        self.model_size = model_size
        use_cuda = bool(torch.cuda.is_available())
        if use_cuda:
            device = "cuda:0"
            try:
                major = torch.cuda.get_device_capability(0)[0]
            except Exception:
                major = 8
            # Ampere(8.x)+ 支持 bf16；更老的 CUDA 卡用 fp16
            dtype = torch.bfloat16 if major >= 8 else torch.float16
        else:
            device = "cpu"
            dtype = torch.float32
        self.device = device
        self.dtype = str(dtype)
        kw = dict(dtype=dtype, device_map=device, max_new_tokens=512)
        try:
            self.model = Qwen3ASRModel.from_pretrained(str(model_dir), max_inference_batch_size=8, **kw)
        except TypeError:
            self.model = Qwen3ASRModel.from_pretrained(str(model_dir), **kw)

    def _one(self, clip, lang):
        res = self.model.transcribe(audio=(clip, 16000), language=lang)
        if not res:
            return ""
        txt = getattr(res[0], "text", None)
        if txt is None and isinstance(res[0], dict):
            txt = res[0].get("text", "")
        return str(txt or "").strip()

    def transcribe_clip(self, clip, lang):
        last = None
        # 优先用 (numpy, sr) 直接喂；不支持时退回临时 wav 文件
        try:
            return self._one(clip, lang)
        except Exception as e:  # noqa: BLE001
            last = e
        import soundfile as sf
        path = None
        try:
            fd, path = tempfile.mkstemp(prefix="qc_", suffix=".wav")
            os.close(fd)
            sf.write(path, clip, 16000)
            res = self.model.transcribe(audio=path, language=lang)
            txt = getattr(res[0], "text", "") if res else ""
            return str(txt or "").strip()
        except Exception as e:  # noqa: BLE001
            last = e
            raise last
        finally:
            if path:
                try:
                    os.remove(path)
                except Exception:
                    pass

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
                print("qwen cuda clip error %.1f-%.1f: %s" % (s, e, ex), file=sys.stderr, flush=True)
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
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--model-size", default="1.7b")
    args = ap.parse_args()

    t0 = time.time()
    eng = QwenCUDA(args.model_dir, args.model_size)
    load_s = time.time() - t0
    segs, dur = eng.transcribe_file(args.audio, args.language)
    elapsed = time.time() - t0
    result = {"segments": segs, "duration": round(dur, 2), "elapsed": round(elapsed, 1),
              "load_s": round(load_s, 1), "device": eng.device, "dtype": eng.dtype,
              "rtf": round(elapsed / dur, 3) if dur else None, "model": args.model_size}
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    print("qwen cuda ok: %d segs, %.1fs audio in %.1fs (load %.1fs, rtf %.3f, %s/%s)" % (
        len(segs), dur, elapsed, load_s, result["rtf"] or 0, eng.device, eng.dtype), flush=True)


if __name__ == "__main__":
    main()
