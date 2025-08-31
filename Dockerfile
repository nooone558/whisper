FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_DiSABLE_PIP_VERSION_CHECK=1 \
    TRANSFORMERS_CACHE=/models/hf \
    HF_HOME=/models/hf \
    CTRANSATE2_FORCE_CUDA=1 \
    WHISPER_MODELS=/models/whisper 

RUN apt-get update && apt-get install -y \
    python3 python3-pip python3-venv \
    ffmpeg \
    git curl ca-certificates && \
    rm -rf /var/lib/apt/lists/*

RUN mkdir -p /app /inputs /outputs /models/hf /models/whisper
WORKDIR /app
COPY requirements.txt /app/requirements.txt
RUN pip3 install --upgrade pip && pip3 install -r /app/requirements.txt
COPY app /app/app
EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]