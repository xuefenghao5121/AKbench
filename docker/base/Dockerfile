# akbench/base：昇腾运行时底座（CANN + torch_npu + vLLM-ascend），目标 linux/arm64（鲲鹏）。
#
# 状态：未在本仓库 CI 中构建（无昇腾镜像仓凭据与 NPU）。版本全部由 ARG 锁定并写入 label，
# 上靶时按目标机的 CANN / 驱动版本改 ARG 后构建：
#   docker build --platform linux/arm64 -t akbench/base:<cann>-<vllm> \
#     --build-arg ASCEND_IMAGE=quay.io/ascend/vllm-ascend:<tag> docker/base
#
# 仿真-only 场景（无 NPU，例如第三方复现套件分）可用纯 Python 底座：
#   --build-arg ASCEND_IMAGE=python:3.12-slim

ARG ASCEND_IMAGE=quay.io/ascend/vllm-ascend:v0.9.1
FROM ${ASCEND_IMAGE}

ARG ASCEND_IMAGE
ARG CANN_VERSION=unpinned
ARG VLLM_ASCEND_VERSION=unpinned
LABEL org.opencontainers.image.title="akbench-base" \
      org.akbench.ascend_image="${ASCEND_IMAGE}" \
      org.akbench.cann_version="${CANN_VERSION}" \
      org.akbench.vllm_ascend_version="${VLLM_ASCEND_VERSION}"

ENV LC_ALL=C.UTF-8 LANG=C.UTF-8 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1

# lscpu / numactl 供 akb doctor 采集指纹；git 供结果包记录 commit
RUN if command -v apt-get >/dev/null; then \
      apt-get update && apt-get install -y --no-install-recommends util-linux numactl git \
      && rm -rf /var/lib/apt/lists/*; \
    elif command -v yum >/dev/null; then \
      yum install -y util-linux numactl git && yum clean all; \
    fi
