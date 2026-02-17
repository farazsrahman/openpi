FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive

# Base + build deps (pkg-config needed for PyAV; wget/xz-utils/nasm for building FFmpeg)
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        python3 \
        python3-pip \
        python3-dev \
        git \
        curl \
        build-essential \
        pkg-config \
        wget \
        xz-utils \
        nasm \
        libnuma-dev \
        rdma-core \
        ibverbs-providers \
        libibverbs1 && \
    rm -rf /var/lib/apt/lists/*

# Build and install FFmpeg 7 from source (PyAV 14.4.0 requires FFmpeg 7)
ARG FFMPEG_VERSION=7.0.2
RUN wget -q https://ffmpeg.org/releases/ffmpeg-${FFMPEG_VERSION}.tar.xz -O /tmp/ffmpeg.tar.xz && \
    tar xf /tmp/ffmpeg.tar.xz -C /tmp && \
    cd /tmp/ffmpeg-${FFMPEG_VERSION} && \
    ./configure --prefix=/usr/local --enable-shared --disable-static --enable-pic && \
    make -j$(nproc) && \
    make install && \
    cd / && \
    rm -rf /tmp/ffmpeg.tar.xz /tmp/ffmpeg-${FFMPEG_VERSION} && \
    echo "/usr/local/lib" > /etc/ld.so.conf.d/ffmpeg.conf && \
    ldconfig

# So PyAV build finds FFmpeg 7 (not system FFmpeg 6)
ENV PKG_CONFIG_PATH=/usr/local/lib/pkgconfig
ENV LD_LIBRARY_PATH=/usr/local/lib

RUN curl -LsSf https://astral.sh/uv/install.sh | sh

# Set working directory
WORKDIR /workspace

# Copy project files
COPY . /workspace/
# Make big_vision installable (upstream has no pyproject.toml)
RUN cp third_party/big_vision.pyproject.toml third_party/big_vision/pyproject.toml 2>/dev/null || true

WORKDIR /workspace
CMD ["/bin/bash"]