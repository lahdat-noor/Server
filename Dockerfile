FROM python:3.10-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    git \
    ca-certificates \
    libasound2-dev \
    libssl-dev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt

RUN pip install --upgrade pip setuptools wheel && \
    pip install --index-url https://download.pytorch.org/whl/cpu torch && \
    pip install -r /app/requirements.txt

RUN python -c "import azure.cognitiveservices.speech as speech; fmt=speech.audio.AudioStreamFormat(samples_per_second=16000,bits_per_sample=16,channels=1); stream=speech.audio.PushAudioInputStream(stream_format=fmt); stream.close(); print('Azure SDK native PCM smoke test OK',speech.__version__)"

RUN python -m pip check

RUN python -c "import sys,platform,importlib.metadata as m; print('BUILD_ENVIRONMENT',sys.version,platform.freedesktop_os_release()); print({name:m.version(name) for name in ['torch','nemo_toolkit','numpy','fastapi','uvicorn','azure-cognitiveservices-speech']})"

COPY . /app

EXPOSE 7860

CMD ["uvicorn", "azure_release_entry:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]
