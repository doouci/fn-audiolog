"""离线说话人分离（NVIDIA Sortformer，经 NeMo 加载，纯 CPU）。

独立子进程运行，由 batch.py 在 Qwen 转写之后调用。
用法:
  python diarize.py --audio /data/audio/x.opus --out /tmp/x.diar.json
输出 JSON:
  {"turns": [{"start": 116.24, "end": 117.2, "speaker": 1}, ...]}
speaker 取值 1~4（模型 0~3 + 1），无语音时 turns 为空列表。
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

MODEL_NAME = os.environ.get("AUDIOLOG_DIAR_MODEL", "nvidia/diar_streaming_sortformer_4spk-v2")


def diarize_file(audio_path):
    from nemo.collections.asr.models import SortformerEncLabelModel

    model = SortformerEncLabelModel.from_pretrained(MODEL_NAME)
    model.eval()
    use_gpu = False
    try:
        import torch
        if torch.cuda.is_available():
            model = model.cuda()
            use_gpu = True
    except Exception:
        use_gpu = False

    # Sortformer 输入要求 16k 单声道 wav
    with tempfile.TemporaryDirectory() as td:
        wav = os.path.join(td, "audio.wav")
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(audio_path),
             "-ac", "1", "-ar", "16000", wav],
            check=True, capture_output=True, timeout=600,
        )
        try:
            preds = model.diarize(audio=[wav], batch_size=1)
        except Exception:
            if not use_gpu:
                raise
            model = model.cpu()
            preds = model.diarize(audio=[wav], batch_size=1)

    turns = []
    if preds:
        for line in preds[0]:
            parts = str(line).split()
            if len(parts) < 3:
                continue
            try:
                st = float(parts[0])
                en = float(parts[1])
                spk_txt = parts[2]
                spk = int("".join(ch for ch in spk_txt if ch.isdigit()) or "0") + 1
            except Exception:
                continue
            spk = max(1, min(4, spk))
            if en > st:
                turns.append({"start": round(st, 2), "end": round(en, 2), "speaker": spk})
    turns.sort(key=lambda t: t["start"])
    return turns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    turns = diarize_file(args.audio)
    Path(args.out).write_text(json.dumps({"turns": turns}, ensure_ascii=False), encoding="utf-8")
    print("diarize ok: %d turns" % len(turns), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as ex:  # noqa: BLE001
        print("diarize failed: %s: %s" % (type(ex).__name__, ex), file=sys.stderr, flush=True)
        sys.exit(2)
