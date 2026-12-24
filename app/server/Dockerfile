# 录音纪要 · CPU 通用版镜像（x86_64，需 AVX2）
# 自包含构建：python:3.11-slim + PyTorch CPU + whisperlivekit(实时链路，默认关闭) + NeMo(Sortformer 说话人分离)
FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_OFFLINE=1

# ffmpeg: 音频转码/压缩；alsa-utils: arecord 采集 USB 麦克风；libportaudio2/libasound2/libsndfile1: 音频库
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg libportaudio2 libasound2 libsndfile1 ca-certificates curl alsa-utils \
    && rm -rf /var/lib/apt/lists/*

# PyTorch CPU 轮子走上海交大镜像（官方 download.pytorch.org 国内较慢）
RUN pip install --no-cache-dir torch==2.9.1 torchaudio==2.9.1 \
        --index-url https://mirror.sjtu.edu.cn/pytorch-wheels/cpu \
        --extra-index-url https://pypi.tuna.tsinghua.edu.cn/simple

RUN pip install --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple \
        "whisperlivekit[listen]==0.2.29"

RUN pip install --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple \
        "nemo-toolkit[asr]>=3.0,<4" "onnx>=1.22.0"

RUN pip install --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple \
        fastapi uvicorn "opencc-python-reimplemented" "funasr~=1.4.1" "openvino>=2024.0"

COPY . /app/server
# 远场小声优化：Silero VAD 阈值可由 WLK_VAD_THRESHOLD 配置（历史实时链路保留）
COPY silero_vad_iterator_patched.py /usr/local/lib/python3.11/site-packages/whisperlivekit/silero_vad_iterator.py

WORKDIR /app/server
EXPOSE 8000
ENTRYPOINT ["bash", "/app/server/start.sh"]
