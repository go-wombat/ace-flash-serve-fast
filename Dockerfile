ARG CUDA_VERSION=13.0.2
ARG ARTIFACTS=build
FROM rust:1.100.1-bookworm AS rust
FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu24.04 AS toolchain
COPY --from=rust /usr/local/rustup /usr/local/rustup
COPY --from=rust /usr/local/cargo/bin /usr/local/cargo/bin
ENV RUSTUP_HOME=/usr/local/rustup PATH=/usr/local/cargo/bin:${PATH}
RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake curl ca-certificates git patch perl && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY scripts/fetch-sources.sh scripts/
RUN scripts/fetch-sources.sh
FROM toolchain AS prepare
RUN apt-get update && apt-get install -y --no-install-recommends python3-venv && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv /opt/setup && /opt/setup/bin/pip install --no-cache-dir uv
ENV PATH=/opt/setup/bin:${PATH}
COPY scripts/prepare-weights.sh scripts/pack-dspark.py scripts/
ENTRYPOINT ["/src/scripts/prepare-weights.sh"]

FROM toolchain AS build
COPY Cargo.toml Cargo.lock build.rs ./
COPY dist/licenses/Deshimmer.txt /out/licenses/Deshimmer.txt
COPY native native
COPY src src
ARG CUDA_ARCH=120
RUN CUDA_ARCH=${CUDA_ARCH} cargo build --locked --release --features cuda \
    && mkdir -p /out/licenses && cp target/release/ace-flash /out/ \
    && cp .runtime/src/ace/LICENSE /out/licenses/ACE-code.txt \
    && cp .runtime/src/ace/src/cpp/src/acestep.cpp.LICENSE /out/licenses/acestep.cpp.txt \
    && cp .runtime/src/llama/LICENSE /out/licenses/llama.cpp.txt

# The lab can package the exact executable built in its persistent CUDA container.
FROM scratch AS packaged
COPY dist/ /out/
FROM ${ARTIFACTS} AS binaries

FROM nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu24.04 AS cuda-runtime
FROM nvidia/cuda:${CUDA_VERSION}-base-ubuntu24.04
# The base provides cudart and the toolkit mounts the host driver. Keep the
# exact cuBLAS and NCCL builds from the matching NVIDIA runtime image.
COPY --from=cuda-runtime /usr/local/cuda/lib64/libcublas*.so.*.* /usr/local/lib/
COPY --from=cuda-runtime /usr/lib/*-linux-gnu/libnccl.so.*.* /usr/local/lib/
COPY --from=cuda-runtime /usr/share/doc/libcublas-*/copyright /licenses/cuBLAS-copyright
COPY --from=cuda-runtime /usr/share/doc/libnccl2/copyright /licenses/NCCL-copyright
RUN ldconfig
COPY --from=binaries /out/ace-flash /usr/local/bin/ace-flash
COPY --from=binaries /out/licenses/ /licenses/
WORKDIR /output
ENTRYPOINT ["ace-flash", "--runtime", "/weights"]
