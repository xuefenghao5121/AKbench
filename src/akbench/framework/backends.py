"""后端抽象：仿真（host-sim / mock）、纯 CPU 实测、外部命令实测与真机运行时。

来源等级（docs/suite-spec.md §4）由后端决定：仿真后端 simulated，加载了过门校准文件的
benchmark 升为 calibrated-sim；cpu-native / external-cmd / vllm-ascend / torch-npu 为 measured。
"""

from __future__ import annotations

import importlib.util
import json
import os
import shlex
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from akbench.executor import RuntimeAdapter
from akbench.framework.machine import Machine

MEASURE_PROTOCOL = "akb-measure/0.1"


class BackendError(RuntimeError):
    """后端不可用或外部测量失败。"""


class Backend:
    name = "abstract"
    tier = "simulated"
    kinds: tuple[str, ...] = ()

    def __init__(self, machine: Machine) -> None:
        self.machine = machine

    def available(self) -> tuple[bool, str]:
        return True, ""

    def tier_for(self, benchmark_id: str) -> str:
        return self.tier

    def describe(self) -> dict[str, Any]:
        ok, reason = self.available()
        return {"name": self.name, "tier": self.tier, "kinds": list(self.kinds),
                "available": ok, "reason": reason}


class SimBackend(Backend):
    """host-sim / mock：graph 走 RuntimeAdapter，analytic 走阶段模型（同一组机器常数）。"""

    def __init__(self, machine: Machine, name: str = "host-sim",
                 calibrations: dict[str, dict[str, Any]] | None = None) -> None:
        super().__init__(machine)
        if name not in ("host-sim", "mock"):
            raise BackendError(f"未知仿真后端 {name!r}")
        self.name = name
        self.kinds = ("graph", "analytic") if name == "host-sim" else ("graph",)
        self.calibrations = dict(calibrations or {})
        for bench_id, record in self.calibrations.items():
            if record.get("gate") != "passed":
                raise BackendError(
                    f"校准文件（{bench_id}）未过校准门（gate={record.get('gate')}），"
                    "host-sim 拒绝加载；见 docs/run-rules.md §6")
            if record.get("machine") not in (None, machine.id):
                raise BackendError(f"校准文件属于机器 {record.get('machine')}，"
                                   f"与当前机器 {machine.id} 不符")

    def tier_for(self, benchmark_id: str) -> str:
        return "calibrated-sim" if benchmark_id in self.calibrations else "simulated"

    def scale(self, benchmark_id: str) -> float:
        record = self.calibrations.get(benchmark_id)
        return float(record["scale"]) if record else 1.0

    def adapter(self) -> RuntimeAdapter:
        sim = self.machine.sim
        if self.name == "mock":
            from akbench.executor.mock_adapter import MockAdapter, MockParams

            return MockAdapter(MockParams(
                npu_hbm_bw_gbps=sim.npu_hbm_bw_gbps, npu_compute_tops=sim.npu_compute_tops,
                cpu_ddr_bw_gbps=sim.cpu_ddr_bw_gbps, cpu_compute_tops=sim.cpu_compute_tops,
                link_bw_gbps=sim.link_bw_gbps))
        from akbench.executor.host_sim import HostSimAdapter, HostSimParams

        return HostSimAdapter(HostSimParams(
            npu_hbm_bw_gbps=sim.npu_hbm_bw_gbps, npu_compute_tops=sim.npu_compute_tops,
            cpu_ddr_bw_gbps=sim.cpu_ddr_bw_gbps, cpu_compute_tops=sim.cpu_compute_tops,
            link_bw_gbps=sim.link_bw_gbps, host_repeat=1))

    def describe(self) -> dict[str, Any]:
        out = super().describe()
        out["calibrated_benchmarks"] = sorted(self.calibrations)
        return out


class CpuNativeBackend(Backend):
    """Domain A：本机 CPU 直接执行，墙钟计时。"""

    name = "cpu-native"
    tier = "measured"
    kinds = ("agentic",)


class ExternalCmdBackend(Backend):
    """外部测量命令：stdin 收请求 JSON，stdout 回样本 JSON（协议见 docs/reproduce.md §4）。"""

    name = "external-cmd"
    tier = "measured"
    kinds = ("graph", "analytic")
    env_var = "AKB_MEASURE_CMD"

    def __init__(self, machine: Machine, cmd: str | None = None, timeout_s: float = 3600) -> None:
        super().__init__(machine)
        self.cmd = cmd or os.environ.get(self.env_var)
        self.timeout_s = timeout_s

    def preflight(self) -> list[str]:
        return []

    def available(self) -> tuple[bool, str]:
        missing = self.preflight()
        if not self.cmd:
            missing.append(f"未配置测量命令（--measure-cmd 或环境变量 {self.env_var}）")
        return (not missing), "；".join(missing)

    def measure(self, request: dict[str, Any]) -> dict[str, Any]:
        ok, reason = self.available()
        if not ok:
            raise BackendError(f"{self.name} 不可用：{reason}")
        payload = dict(request, protocol=MEASURE_PROTOCOL, machine=self.machine.id)
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(shlex.split(self.cmd), input=json.dumps(payload),
                                  capture_output=True, text=True, timeout=self.timeout_s)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise BackendError(f"测量命令执行失败：{exc}") from exc
        wall_ms = (time.perf_counter() - t0) * 1e3
        if proc.returncode != 0:
            raise BackendError(f"测量命令退出码 {proc.returncode}：{proc.stderr.strip()[:300]}")
        try:
            reply = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            raise BackendError(f"测量命令输出不是 JSON：{exc}") from exc
        samples = reply.get("samples")
        if (not isinstance(samples, list) or not samples
                or not all(isinstance(s, (int, float)) and s > 0 for s in samples)):
            raise BackendError("测量命令输出缺少正数样本数组 samples")
        reply["wall_ms"] = round(wall_ms, 3)
        return reply


class VllmAscendBackend(ExternalCmdBackend):
    """推理真机：vLLM-ascend 上的测量命令；预检 NPU 驱动与运行时。"""

    name = "vllm-ascend"
    kinds = ("graph", "analytic")
    env_var = "AKB_VLLM_MEASURE_CMD"

    def preflight(self) -> list[str]:
        missing = []
        if shutil.which("npu-smi") is None:
            missing.append("未找到 npu-smi（无昇腾驱动）")
        for module in ("vllm", "vllm_ascend", "torch_npu"):
            if importlib.util.find_spec(module) is None:
                missing.append(f"未安装 {module}")
        return missing


class TorchNpuBackend(ExternalCmdBackend):
    """训练真机：torch_npu / MindSpeed 上的测量命令。"""

    name = "torch-npu"
    kinds = ("analytic",)
    env_var = "AKB_TRAIN_MEASURE_CMD"

    def preflight(self) -> list[str]:
        missing = []
        if shutil.which("npu-smi") is None:
            missing.append("未找到 npu-smi（无昇腾驱动）")
        if importlib.util.find_spec("torch_npu") is None:
            missing.append("未安装 torch_npu")
        return missing


BACKEND_NAMES = ("host-sim", "mock", "cpu-native", "external-cmd", "vllm-ascend", "torch-npu")


def load_calibrations(files: list[Path] | None) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for path in files or []:
        record = json.loads(Path(path).read_text(encoding="utf-8"))
        bench = record.get("benchmark")
        if not bench:
            raise BackendError(f"{path}: 校准文件缺 benchmark 字段")
        out[str(bench)] = record
    return out


def create_backend(name: str, machine: Machine, *, measure_cmd: str | None = None,
                   calibrations: dict[str, dict[str, Any]] | None = None) -> Backend:
    if name in ("host-sim", "mock"):
        return SimBackend(machine, name, calibrations)
    if calibrations:
        raise BackendError("校准文件只适用于 host-sim / mock")
    if name == "cpu-native":
        return CpuNativeBackend(machine)
    if name == "external-cmd":
        return ExternalCmdBackend(machine, measure_cmd)
    if name == "vllm-ascend":
        return VllmAscendBackend(machine, measure_cmd)
    if name == "torch-npu":
        return TorchNpuBackend(machine, measure_cmd)
    raise BackendError(f"未知后端 {name!r}；可选：{', '.join(BACKEND_NAMES)}")
