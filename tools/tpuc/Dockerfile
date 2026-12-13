# TPU-MLIR 1.31 conversion environment for ACT (cv181x / SG2002)
#
# The official TPU-MLIR wheel is glibc 2.35 (Ubuntu 22.04), so this image is
# based on Ubuntu 22.04 rather than Debian 12: the wheel bundles libc.so.6 and
# mixing it with a newer system glibc fails at import time.
#
# Build on aarch64 hosts requires binfmt qemu-x86_64:
#   sudo apt install qemu-user-static binfmt-support
#   docker build --platform linux/amd64 -t proj57-tpuc:1.31 tools/tpuc
#
# Behind a registry mirror, override the base image:
#   --build-arg BASE_IMAGE=docker.1panel.live/library/ubuntu:22.04
ARG BASE_IMAGE=ubuntu:22.04
FROM ${BASE_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive
ARG PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
ARG TPU_MLIR_WHEEL_URL=https://github.com/sophgo/tpu-mlir/releases/download/v1.31/tpu_mlir-1.31-py3-none-any.whl

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      python3 python3-pip libexpat1 ca-certificates curl \
 && rm -rf /var/lib/apt/lists/*

# The wheel is a GitHub release asset, not on PyPI.
# Keep the original filename: pip validates the wheel name.
RUN wheel="/tmp/$(basename "$TPU_MLIR_WHEEL_URL")" \
 && curl -fsSL -o "$wheel" "$TPU_MLIR_WHEEL_URL" \
 && pip3 install --no-cache-dir -i "$PIP_INDEX_URL" --no-deps "$wheel" \
 && rm -f "$wheel" \
 && pip3 install --no-cache-dir -i "$PIP_INDEX_URL" \
      "numpy==1.24.3" "onnx==1.14.1" "protobuf==3.20.3" "tqdm==4.65.0" "pillow==10.0.0" \
      "plotly==5.15.0" "scipy==1.11.1" "opencv-python-headless==4.8.0.74" "graphviz==0.20.1" \
      flatbuffers pandas "scikit-learn==1.6.1" "scikit-image==0.21.0" \
      "onnxruntime==1.16.3" "onnxruntime_extensions==0.14.0" \
      "transformers==5.6.2" "onnxsim==0.4.17" psutil pyyaml

# OnnxOpt.py imports torch unconditional but only uses it for custom ops,
# which this model does not have. Keep the import optional instead of pulling
# a multi-GB torch wheel.
# Note: a RUN heredoc is silently swallowed by the classic Docker builder,
# so use sed (the step then actually runs).
RUN sed -i 's/^import torch$/try:\n    import torch\nexcept ImportError:\n    torch = None/' \
      /usr/local/lib/python3.10/dist-packages/tpu_mlir/python/transform/OnnxOpt.py \
 && grep -q '^except ImportError:' /usr/local/lib/python3.10/dist-packages/tpu_mlir/python/transform/OnnxOpt.py

ENV OMP_NUM_THREADS=4
WORKDIR /proj
