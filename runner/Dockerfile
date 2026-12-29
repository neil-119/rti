# syntax=docker/dockerfile:1.7

FROM --platform=linux/arm64 nvidia/cuda:13.0.0-devel-ubuntu24.04 AS builder

ARG CUDA_COMPUTE_CAP=121
ARG CUDARC_CUDA_VERSION=13000

ENV DEBIAN_FRONTEND=noninteractive \
    CUDA_COMPUTE_CAP=${CUDA_COMPUTE_CAP} \
    CUDA_TOOLKIT_ROOT_DIR=/usr/local/cuda \
    CUDA_PATH=/usr/local/cuda \
    CUDARC_CUDA_VERSION=${CUDARC_CUDA_VERSION} \
    NVCC_THREADS=4 \
    CARGO_HOME=/usr/local/cargo \
    RUSTUP_HOME=/usr/local/rustup \
    PATH=/usr/local/cargo/bin:/usr/local/cuda/bin:${PATH}

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        curl \
        git \
        pkg-config \
    && rm -rf /var/lib/apt/lists/*

RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable

WORKDIR /app/src-tauri

COPY src-tauri/Cargo.toml src-tauri/Cargo.lock src-tauri/build.rs ./
COPY src-tauri/src ./src

RUN --mount=type=cache,target=/usr/local/cargo/registry,id=rti-cargo-registry \
    --mount=type=cache,target=/usr/local/cargo/git,id=rti-cargo-git \
    --mount=type=cache,target=/app/src-tauri/target,id=rti-runner-arm64-target \
    mkdir -p /app/src-tauri/target/candle-flash-attn \
    && if [ ! -f /app/src-tauri/target/candle-flash-attn/libflashattention.a ]; then \
         rm -rf /app/src-tauri/target/release/build/candle-flash-attn* /app/src-tauri/target/release/.fingerprint/candle-flash-attn*; \
       fi \
    && CANDLE_FLASH_ATTN_BUILD_DIR=/app/src-tauri/target/candle-flash-attn \
    RUSTFLAGS="-C target-feature=+fp16" \
    cargo build --release --locked --no-default-features --features cuda,flash-attn --bin rti-runner \
    && cp /app/src-tauri/target/release/rti-runner /usr/local/bin/rti-runner \
    && (strip /usr/local/bin/rti-runner || true)


FROM --platform=linux/arm64 nvidia/cuda:13.0.0-runtime-ubuntu24.04 AS runtime

LABEL org.opencontainers.image.source="https://github.com/neil-119/rti" \
      org.opencontainers.image.description="RTI headless CLI runner (NVIDIA DGX Spark ARM64 · CUDA 13.0 · sm_121 + FlashAttention2)" \
      org.opencontainers.image.licenses="MIT"

ENV DEBIAN_FRONTEND=noninteractive \
    RTI_MODELS_DIR=/models \
    RTI_ENCLAVE_DIR=/data/enclave \
    RTI_STATE_DIR=/data/state \
    LD_LIBRARY_PATH=/usr/local/cuda/lib64:/usr/local/nvidia/lib:/usr/local/nvidia/lib64

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /usr/local/bin/rti-runner /usr/local/bin/rti-runner

RUN mkdir -p /models /data/enclave /data/state && chmod 700 /data/state

VOLUME ["/models", "/data/enclave", "/data/state"]

EXPOSE 8787

ENTRYPOINT ["/usr/local/bin/rti-runner"]
CMD ["--headless"]
