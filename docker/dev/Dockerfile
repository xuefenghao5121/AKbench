# akbench/dev：base + 源码（可编辑安装）+ lint / 测试工具，开发与 CI 用。
#   docker build -t akbench/dev:<version> --build-arg BASE=akbench/base:<tag> -f docker/dev/Dockerfile .
# 构建上下文是仓库根目录。

ARG BASE=akbench/base:latest
FROM ${BASE}

WORKDIR /opt/akbench
COPY . /opt/akbench
RUN python3 -m pip install -e . ruff pytest
ENV AKB_ROOT=/opt/akbench

CMD ["bash", "scripts/run_tests.sh"]
