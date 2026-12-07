"""akb doctor：硬件指纹采集与环境自检（workplan I1）。

双轨约束（workplan 全局规则 8）：
- 架构双轨：arch 为指纹一等字段，x86_64 与 aarch64 走同一解析路径，不做架构假设；
- locale 双轨：lscpu 字段名兼容中英文标签，采集统一强制 LC_ALL=C 归一化；
- NPU 解析按容错正则实现（npu-smi 表格列随驱动版本变化），字段缺失不致命；
- 本机无 NPU 时 degraded 明确标注缺失项，而不是失败。
"""

from __future__ import annotations

import json
import os
import platform
import re
import subprocess
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

SCHEMA_VERSION = "0.1.0"

#: 命令运行器签名：输入命令列表，返回 stdout；失败抛异常
Runner = Callable[[list[str]], str]


def _run(cmd: list[str]) -> str:
    """执行命令并返回 stdout。强制 C locale，超时 15s，非零退出码视为失败。"""
    env = dict(os.environ, LC_ALL="C", LANG="C")
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15, env=env)
    if proc.returncode != 0:
        detail = (proc.stderr or "").strip()[:200]
        raise RuntimeError(f"{cmd[0]} exited with {proc.returncode}: {detail}")
    return proc.stdout


# ---------------------------------------------------------------- lscpu 解析

#: lscpu 标签（中英双语）-> 规范字段名
_LSCPU_TEXT_LABELS = {
    "arch": ("Architecture", "架构"),
    "model": ("Model name", "型号名称"),
    "total_cores": ("CPU(s)", "CPU"),
    "sockets": ("Socket(s)", "座"),
    "cores_per_socket": ("Core(s) per socket", "每个座的核数"),
    "threads_per_core": ("Thread(s) per core", "每个核的线程数"),
    "numa_node_count": ("NUMA node(s)", "NUMA 节点"),
}

#: NUMA 节点 CPU 范围行的键名（中英双语）
_NUMA_RANGE_RE = re.compile(r"^(?:NUMA node|NUMA 节点)(\d+)\s+CPU(?:\(s\))?$")


def parse_lscpu(text: str) -> dict:
    """解析 `lscpu` 输出为 CPU 指纹（纯函数，双语标签通用，x86_64/aarch64 通用）。"""
    fields: dict[str, str] = {}
    for line in text.splitlines():
        # 中文 locale 的 lscpu 用全角冒号"："，英文用 ASCII ":"，两者都认
        key, sep, value = line.partition(":")
        if not sep:
            key, sep, value = line.partition("：")
        if sep:
            fields[key.strip()] = value.strip()

    def first_text(*labels):
        for label in labels:
            if fields.get(label):
                return fields[label]
        return None

    def first_int(*labels):
        for label in labels:
            m = re.search(r"\d+", fields.get(label, ""))
            if m:
                return int(m.group())
        return None

    fp = {}
    for canon, labels in _LSCPU_TEXT_LABELS.items():
        if canon in ("arch", "model"):
            fp[canon] = first_text(*labels)
        else:
            fp[canon] = first_int(*labels)

    numa_cpu_ranges = {}
    for key, value in fields.items():
        m = _NUMA_RANGE_RE.match(key)
        if m:
            numa_cpu_ranges[f"node{m.group(1)}"] = value
    fp["numa_cpu_ranges"] = numa_cpu_ranges
    return fp


# -------------------------------------------------------------- npu-smi 解析

_NPU_TOOL_RE = re.compile(r"npu-smi\s+v?(\d[\w.]*)")
_NPU_DRIVER_RE = re.compile(r"Version:\s*v?(\d[\w.]*)")
_NPU_DEV_RE = re.compile(
    r"^\|\s*(\d+)\s+(\S+)\s*\|\s*(OK|Alarm|Fault)\s*\|", re.MULTILINE
)
# PCI BDF 三段均为 16 进制：domain(4):bus(2):device(2).function
_NPU_BUS_RE = re.compile(
    r"^\|\s*(\d+)\s+\d+\s*\|\s*([0-9A-Fa-f]{4}:[0-9A-Fa-f]{2}:[0-9A-Fa-f]{2}\.\d)\s*\|(.*)$",
    re.MULTILINE,
)
_NPU_MEM_RE = re.compile(r"(\d+)\s*/\s*(\d+)")


def parse_npu_smi(text: str) -> dict:
    """解析 `npu-smi info` 表格输出（容错正则，列布局变化不致命）。

    返回 {"tool_version", "driver_version", "devices": [{id, name, health,
    bus_id, memory_used_mb, memory_total_mb}]}。完全无法识别时抛 ValueError。
    """
    tool = driver = None
    m = _NPU_TOOL_RE.search(text)
    if m:
        tool = m.group(1)
    m = _NPU_DRIVER_RE.search(text)
    if m:
        driver = m.group(1)

    bus_info: dict[str, dict] = {}
    for npu_id, bus_id, rest in _NPU_BUS_RE.findall(text):
        if npu_id not in bus_info:
            entry: dict = {"bus_id": bus_id}
            mem = _NPU_MEM_RE.search(rest)
            if mem:
                entry["memory_used_mb"] = int(mem.group(1))
                entry["memory_total_mb"] = int(mem.group(2))
            bus_info[npu_id] = entry

    devices = []
    for npu_id, name, health in _NPU_DEV_RE.findall(text):
        device = {"id": int(npu_id), "name": name, "health": health}
        device.update(bus_info.get(npu_id, {}))
        devices.append(device)

    if not devices and tool is None:
        raise ValueError("no recognizable npu-smi table content")
    return {"tool_version": tool, "driver_version": driver, "devices": devices}


# ------------------------------------------------------------- CANN 版本探测


def detect_cann_version() -> str | None:
    """探测 CANN toolkit 版本（version.cfg），不存在返回 None。"""
    home = os.environ.get("ASCEND_TOOLKIT_HOME", "/usr/local/Ascend/ascend-toolkit")
    version_cfg = Path(home) / "latest" / "version.cfg"
    try:
        text = version_cfg.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    m = re.search(r"^\s*Version\s*=\s*(\S+)", text, re.MULTILINE)
    return m.group(1) if m else None


# --------------------------------------------------------------- 指纹汇总


def collect(runner: Runner = _run) -> dict:
    """采集完整硬件指纹。命令缺失/失败进 degraded 列表，不抛异常。"""
    degraded: list[str] = []

    try:
        cpu = parse_lscpu(runner(["lscpu"]))
    except (FileNotFoundError, RuntimeError, subprocess.TimeoutExpired):
        cpu = {}
        degraded.append("lscpu unavailable")

    devices: list[dict] = []
    npu_meta = {"tool_version": None, "driver_version": None}
    try:
        npu = parse_npu_smi(runner(["npu-smi", "info"]))
        devices = npu["devices"]
        npu_meta = {
            "tool_version": npu["tool_version"],
            "driver_version": npu["driver_version"],
        }
    except FileNotFoundError:
        degraded.append("npu-smi unavailable")
    except RuntimeError:
        degraded.append("npu-smi execution failed")
    except subprocess.TimeoutExpired:
        degraded.append("npu-smi execution failed")
    except ValueError:
        degraded.append("npu-smi output unparseable")

    cann = detect_cann_version()
    if cann is None:
        degraded.append("CANN toolkit not found")

    host_arch = platform.machine()
    if cpu.get("arch") and cpu["arch"] != host_arch:
        degraded.append(f"lscpu arch ({cpu['arch']}) != host arch ({host_arch})")

    return {
        "schema_version": SCHEMA_VERSION,
        "akbench_version": _akbench_version(),
        "captured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "host_arch": host_arch,
        "cpu": cpu,
        "devices": devices,
        "npu": npu_meta,
        "cann": cann,
        "degraded": degraded,
        "comparison": None,
    }


def _akbench_version() -> str:
    from akbench import __version__

    return __version__


# ------------------------------------------------------------- 指纹比对


def compare(actual: dict, reference: dict) -> dict:
    """将实测指纹与 metadata 参考文件比对，返回 match/drift 与差异清单。"""
    diffs: list[dict] = []

    def check(field: str, expected, got):
        if expected is not None and got != expected:
            diffs.append({"field": field, "expected": expected, "actual": got})

    ref_cpu = reference.get("cpu", {})
    act_cpu = actual.get("cpu", {})
    check("cpu.arch", ref_cpu.get("arch"), act_cpu.get("arch"))
    check("cpu.model", ref_cpu.get("model"), act_cpu.get("model"))
    check("cpu.total_cores", ref_cpu.get("total_cores"), act_cpu.get("total_cores"))
    check("cpu.numa_node_count", ref_cpu.get("numa_node_count"), act_cpu.get("numa_node_count"))

    ref_npu = reference.get("npu", {})
    check("npu.count", ref_npu.get("count"), len(actual.get("devices") or []))
    if ref_npu.get("model"):
        names = sorted({d.get("name") for d in actual.get("devices") or [] if d.get("name")})
        if names and ref_npu["model"] not in names:
            diffs.append(
                {"field": "npu.model", "expected": ref_npu["model"], "actual": names}
            )

    check("software.cann_version", reference.get("software", {}).get("cann_version"),
          actual.get("cann"))

    return {"status": "match" if not diffs else "drift", "differences": diffs}


_CPU_BACKFILL = ("arch", "model", "total_cores", "sockets", "cores_per_socket",
                 "threads_per_core", "numa_node_count", "numa_cpu_ranges")


def backfill(report: dict, metadata: dict) -> tuple[dict, list[dict]]:
    """用本机指纹回填 metadata 参考文件，返回 (新 metadata, 变更清单)。

    只覆盖指纹实测到的字段；缺失项（如无 NPU）保留原值并在 provenance 中注明。
    HBM 预算取各卡 memory_total_mb 的最小值（GiB，向下取整）。
    """
    import copy

    out = copy.deepcopy(metadata)
    changes: list[dict] = []

    def put(section: str, field: str, value) -> None:
        if value in (None, {}, []):
            return
        block = out.setdefault(section, {})
        if block.get(field) != value:
            changes.append({"field": f"{section}.{field}", "old": block.get(field), "new": value})
            block[field] = value

    cpu = report.get("cpu") or {}
    for field in _CPU_BACKFILL:
        put("cpu", field, cpu.get(field))
    put("capacity", "cpu_cores_available", cpu.get("total_cores"))
    devices = report.get("devices") or []
    if devices:
        put("npu", "count", len(devices))
        names = sorted({d["name"] for d in devices if d.get("name")})
        if len(names) == 1:
            put("npu", "model", names[0])
        totals = [d["memory_total_mb"] for d in devices if d.get("memory_total_mb")]
        if totals:
            put("capacity", "hbm_budget_gib", min(totals) // 1024)
    put("software", "cann_version", report.get("cann"))
    put("software", "driver_version", (report.get("npu") or {}).get("driver_version"))

    missing = [d for d in report.get("degraded") or []]
    state = "measured" if not missing else "partially measured"
    out["provenance"] = (f"{state} — akb doctor --backfill {report.get('captured_at')} "
                         f"({report.get('host_arch')})"
                         + (f"；未回填：{'; '.join(missing)}" if missing else ""))
    return out, changes


def load_reference(path: Path) -> dict:
    """加载 metadata 参考文件；同目录存在 schema.json 时先做 JSON Schema 校验。"""
    data = json.loads(path.read_text(encoding="utf-8"))
    schema_path = path.parent / "schema.json"
    if schema_path.exists():
        import jsonschema

        jsonschema.validate(data, json.loads(schema_path.read_text(encoding="utf-8")))
    return data
