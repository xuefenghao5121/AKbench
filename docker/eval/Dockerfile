# akbench/eval：冻结评测 harness，tag = akbench 版本。docker run 即评测：
#   docker build -t akbench/eval:<version> --build-arg BASE=akbench/base:<tag> -f docker/eval/Dockerfile .
#   bash docker/eval/run.sh suite run akb-infer --backend vllm-ascend --measure-cmd ...
# 容器内源码只读安装，结果写挂载的 /results。构建上下文是仓库根目录。

ARG BASE=akbench/base:latest
FROM ${BASE}

ARG AKBENCH_VERSION=dev
LABEL org.opencontainers.image.title="akbench-eval" \
      org.akbench.version="${AKBENCH_VERSION}"

WORKDIR /opt/akbench
COPY . /opt/akbench
RUN python3 -m pip install . && rm -rf build *.egg-info
ENV AKB_ROOT=/opt/akbench

VOLUME ["/results"]
ENTRYPOINT ["akb"]
CMD ["suite", "list"]
