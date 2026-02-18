FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y \
    libglib2.0-0 \
    libjpeg62-turbo \
    libpng16-16 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    onnxruntime \
    numpy \
    pillow

COPY . /app

CMD ["bash"]