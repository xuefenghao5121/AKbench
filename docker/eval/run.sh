#!/usr/bin/env bash
# docker run 即评测：把昇腾设备、驱动与结果目录挂进 akbench/eval 容器，参数原样交给 akb。
#   bash docker/eval/run.sh doctor --json
#   bash docker/eval/run.sh suite run akb-infer --backend host-sim -o /results
# 环境变量：AKB_EVAL_IMAGE（默认 akbench/eval:<akb 版本>）、AKB_RESULTS（默认 ./results）、
#           AKB_DOCKER_DRY_RUN=1 只打印 docker 命令。
set -euo pipefail

version=$(python3 -c "import akbench; print(akbench.__version__)" 2>/dev/null || echo latest)
image=${AKB_EVAL_IMAGE:-akbench/eval:${version}}
results=${AKB_RESULTS:-$PWD/results}

args=(run --rm --network host --ipc host -v "$results:/results")
# 宿主存在的昇腾设备节点与驱动目录才挂载；无 NPU 时容器只能跑仿真与 cpu-native
for dev in /dev/davinci_manager /dev/devmm_svm /dev/hisi_hdc /dev/davinci[0-9]*; do
  [[ -e "$dev" ]] && args+=(--device "$dev")
done
for path in /usr/local/Ascend/driver /usr/local/dcmi /usr/local/bin/npu-smi /etc/ascend_install.info; do
  [[ -e "$path" ]] && args+=(-v "$path:$path:ro")
done
args+=("$image" "$@")

if [[ "${AKB_DOCKER_DRY_RUN:-0}" == "1" ]]; then
  printf 'docker'
  printf ' %q' "${args[@]}"
  printf '\n'
  exit 0
fi
exec docker "${args[@]}"
