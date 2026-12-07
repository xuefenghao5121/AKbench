"""校准：真机样本 → host-sim 缩放系数 k + 校准门（docs/run-rules.md §6）。

流程（与 benchmark 类型无关，只依赖插件契约）：
1. `akb calibrate measure`：在目标机上用 measured 后端跑 benchmark 声明的拟合集与留出集配置，
   写出样本文件（akb-calibration-samples/0.1）；
2. `akb calibrate import`：同一组配置在 host-sim（k=1）上仿真，用拟合集拟合
   k = median(实测 / 仿真)，在留出集上报告 MAPE，按 case 报告配置排序的 Spearman ρ；
3. 过门写 gate=passed，host-sim 才会加载（来源升为 calibrated-sim）。

Spearman 用全部配置（拟合 + 留出）排序：k 是统一缩放，不改变排序，拟合集不会泄漏到 ρ。
"""

from __future__ import annotations

import hashlib
import json
import statistics
from pathlib import Path
from typing import Any

from akbench import __version__, paths
from akbench.framework.backends import Backend, SimBackend
from akbench.framework.machine import Machine
from akbench.framework.plugin import BenchmarkError, BenchmarkPlugin

#: tentative 阈值，G0 裁决后只改这里
GATE = {"mape_max": 0.15, "spearman_min": 0.8}
SAMPLES_FORMAT = "akb-calibration-samples/0.1"
CALIBRATION_FORMAT = "akb-calibration/0.1"
MIN_CONFIGS_FOR_RANK = 3


class CalibrationError(RuntimeError):
    """样本文件与 benchmark / 机器不匹配，或声明缺失。"""


def declared_sets(plugin: BenchmarkPlugin) -> tuple[list[str], list[str]]:
    block = plugin.spec.raw.get("calibration") or {}
    fit = [str(x) for x in block.get("fit") or []]
    holdout = [str(x) for x in block.get("holdout") or []]
    if not fit:
        raise CalibrationError(f"{plugin.spec.id}: benchmark.yaml 未声明 calibration.fit")
    overlap = set(fit) & set(holdout)
    if overlap:
        raise CalibrationError(f"{plugin.spec.id}: 拟合集与留出集重叠 {sorted(overlap)}")
    return fit, holdout


def resolve_config(plugin: BenchmarkPlugin, ref: str, machine: Machine) -> dict[str, Any]:
    """配置引用：带 / 或 .json/.yaml 后缀的是文件（./ 相对 benchmark 目录），否则是命名配置。"""
    if "/" in ref or ref.endswith((".json", ".yaml", ".yml")):
        return plugin.load_config(plugin.spec.resolve(ref), machine)
    return plugin.named_config(ref, machine)


def _case_medians(plugin: BenchmarkPlugin, backend: Backend, machine: Machine, ref: str,
                  repeats: int) -> tuple[dict[str, list[float]], dict[str, Any]]:
    config = resolve_config(plugin, ref, machine)
    errors = plugin.validate_config(config, machine)
    if errors:
        raise CalibrationError(f"{plugin.spec.id} 校准配置 {ref} 非法：{errors[:3]}")
    run = plugin.run(backend, config, machine, repeats=repeats, label=f"calib:{ref}")
    if not run.correctness.ok:
        raise CalibrationError(f"{plugin.spec.id} 校准配置 {ref} 正确性未通过："
                               f"{run.correctness.basis} {run.correctness.errors[:3]}")
    return {c.case_id: list(c.samples) for c in run.cases}, run.as_dict()


def measure(plugin: BenchmarkPlugin, backend: Backend, machine: Machine,
            repeats: int = 3) -> dict[str, Any]:
    """在目标机上跑拟合集 + 留出集，返回样本文件内容。"""
    if backend.tier_for(plugin.spec.id) != "measured":
        raise CalibrationError("calibrate measure 需要 measured 后端（external-cmd / vllm-ascend "
                               "/ torch-npu / cpu-native）")
    fit, holdout = declared_sets(plugin)
    records = []
    for ref in fit + holdout:
        samples, run = _case_medians(plugin, backend, machine, ref, repeats)
        for case_id, values in samples.items():
            records.append({"config": ref, "set": "fit" if ref in fit else "holdout",
                            "case_id": case_id, "samples": [round(v, 6) for v in values]})
    return {
        "format": SAMPLES_FORMAT,
        "benchmark": plugin.spec.id,
        "version": plugin.spec.version,
        "definition_sha256": plugin.spec.definition_sha256(),
        "machine": machine.id,
        "backend": backend.name,
        "dimension": plugin.spec.primary_metric.name,
        "repeats": repeats,
        "akbench_version": __version__,
        "records": records,
    }


def _ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(xs: list[float], ys: list[float]) -> float:
    rx, ry = _ranks(xs), _ranks(ys)
    mx, my = statistics.mean(rx), statistics.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else 0.0


def fit(plugin: BenchmarkPlugin, machine: Machine, samples: dict[str, Any],
        samples_path: Path | None = None) -> dict[str, Any]:
    """拟合 k 并判定校准门，返回校准文件内容（gate 为 passed / failed）。"""
    spec = plugin.spec
    if samples.get("format") != SAMPLES_FORMAT:
        raise CalibrationError(f"样本文件格式应为 {SAMPLES_FORMAT}")
    if samples.get("benchmark") != spec.id:
        raise CalibrationError(f"样本属于 {samples.get('benchmark')}，不是 {spec.id}")
    if samples.get("definition_sha256") != spec.definition_sha256():
        raise CalibrationError(f"{spec.id} 定义已变（definition_sha256 不符），样本需重新采集")
    if samples.get("machine") != machine.id:
        raise CalibrationError(f"样本采自机器 {samples.get('machine')}，与 --machine "
                               f"{machine.id} 不符")
    fit_set, holdout_set = declared_sets(plugin)
    sim_backend = SimBackend(machine, "host-sim")
    sim: dict[str, dict[str, float]] = {}
    points = []
    for rec in samples.get("records") or []:
        ref = str(rec["config"])
        if ref not in fit_set and ref not in holdout_set:
            raise CalibrationError(f"样本配置 {ref} 不在 benchmark 声明的拟合集/留出集中")
        if ref not in sim:
            per_case, _ = _case_medians(plugin, sim_backend, machine, ref, 1)
            sim[ref] = {cid: statistics.median(v) for cid, v in per_case.items()}
        case_id = str(rec["case_id"])
        if case_id not in sim[ref]:
            raise CalibrationError(f"样本 case {case_id} 不在 {spec.id} 中")
        values = [float(v) for v in rec["samples"]]
        if not values or min(values) <= 0:
            raise CalibrationError(f"{ref}/{case_id}: 样本须为正数")
        points.append({"config": ref, "set": "fit" if ref in fit_set else "holdout",
                       "case_id": case_id, "measured": statistics.median(values),
                       "sim": sim[ref][case_id]})
    fit_points = [p for p in points if p["set"] == "fit"]
    hold_points = [p for p in points if p["set"] == "holdout"]
    if not fit_points:
        raise CalibrationError("样本中没有拟合集记录")
    k = statistics.median(p["measured"] / p["sim"] for p in fit_points)

    for p in points:
        p["predicted"] = k * p["sim"]
        p["ape"] = abs(p["predicted"] - p["measured"]) / p["measured"]
    mape = statistics.mean(p["ape"] for p in hold_points) if hold_points else None

    by_case: dict[str, list[dict[str, Any]]] = {}
    for p in points:
        by_case.setdefault(p["case_id"], []).append(p)
    rho_cases = {}
    for case_id, group in sorted(by_case.items()):
        if len(group) >= MIN_CONFIGS_FOR_RANK:
            rho_cases[case_id] = round(spearman([g["sim"] for g in group],
                                                [g["measured"] for g in group]), 6)
    rho = statistics.mean(rho_cases.values()) if rho_cases else None

    reasons = []
    if mape is None:
        reasons.append("无留出集样本，无法评估预测误差")
    elif mape > GATE["mape_max"]:
        reasons.append(f"留出集 MAPE {mape:.2%} > {GATE['mape_max']:.0%}")
    if rho is None:
        reasons.append(f"没有任何 case 覆盖 ≥{MIN_CONFIGS_FOR_RANK} 个配置，无法评估排序")
    elif rho < GATE["spearman_min"]:
        reasons.append(f"配置排序 Spearman ρ {rho:.3f} < {GATE['spearman_min']}")

    source = {"backend": samples.get("backend"), "repeats": samples.get("repeats"),
              "records": len(points)}
    if samples_path is not None:
        source["path"] = paths.relative(samples_path)
        source["sha256"] = hashlib.sha256(Path(samples_path).read_bytes()).hexdigest()
    return {
        "format": CALIBRATION_FORMAT,
        "benchmark": spec.id,
        "version": spec.version,
        "definition_sha256": spec.definition_sha256(),
        "machine": machine.id,
        "dimension": spec.primary_metric.name,
        "scale": round(k, 6),
        "fit": {"configs": fit_set, "points": len(fit_points)},
        "holdout": {"configs": holdout_set, "points": len(hold_points),
                    "mape": round(mape, 6) if mape is not None else None},
        "spearman": {"mean": round(rho, 6) if rho is not None else None, "per_case": rho_cases},
        "gate": "passed" if not reasons else "failed",
        "gate_thresholds": dict(GATE),
        "gate_reasons": reasons,
        "points": [{k_: (round(v, 6) if isinstance(v, float) else v) for k_, v in p.items()}
                   for p in points],
        "source": source,
        "akbench_version": __version__,
    }


def check_record(record: dict[str, Any], plugin: BenchmarkPlugin) -> None:
    """host-sim 加载校准文件前的一致性检查。"""
    expected = record.get("definition_sha256")
    if expected and expected != plugin.spec.definition_sha256():
        raise BenchmarkError(f"{plugin.spec.id} 的校准文件对应旧定义（definition_sha256 不符），"
                             "需重新校准")


def dumps(obj: dict[str, Any]) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=1) + "\n"
