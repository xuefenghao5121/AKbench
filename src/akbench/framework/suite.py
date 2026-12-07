"""SuiteRunner：按套件逐 benchmark 跑 base（与可选 peak），对参考机计分并判定规则。"""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from akbench import __version__, paths
from akbench.framework import scorecard
from akbench.framework.backends import Backend
from akbench.framework.machine import Machine
from akbench.framework.plugin import BenchmarkError, BenchmarkPlugin, BenchmarkRun
from akbench.framework.registry import registry
from akbench.framework.spec import SpecError, SuiteSpec

RESULT_FORMAT = "akb-result/1.0"
REFERENCE_FORMAT = "akb-reference/1.0"


class SuiteError(RuntimeError):
    """套件无法出分（参考值缺失/过期、配置非法等）。"""


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                             cwd=paths.repo_root(), timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() or None if out.returncode == 0 else None


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def repeats_for(backend: Backend, bench_id: str, suite: SuiteSpec | None,
                override: int | None) -> int:
    if backend.tier_for(bench_id) != "measured":
        return 1
    if override is not None:
        return override
    return suite.min_repeats_measured if suite else 3


def run_config(plugin: BenchmarkPlugin, backend: Backend, machine: Machine,
               config: dict[str, Any], label: str, repeats: int) -> BenchmarkRun:
    errors = plugin.validate_config(config, machine)
    if errors:
        raise SuiteError(f"{plugin.spec.id} 的 {label} 配置非法：{errors[:3]}")
    return plugin.run(backend, config, machine, repeats=repeats, label=label)


def peak_config_path(peak_dir: Path | None, bench_id: str) -> Path | None:
    if peak_dir is None:
        return None
    for suffix in (".json", ".yaml", ".yml"):
        path = Path(peak_dir) / f"{bench_id}{suffix}"
        if path.is_file():
            return path
    return None


# -- 参考值 ------------------------------------------------------------------


def build_reference(suite: SuiteSpec, backend: Backend, machine: Machine,
                    repeats: int | None = None) -> dict[str, Any]:
    reg = registry()
    benches: dict[str, Any] = {}
    tiers = []
    for bench_id in suite.benchmarks:
        plugin = reg.plugin(bench_id)
        run = run_config(plugin, backend, machine, plugin.default_config(machine), "base",
                         repeats_for(backend, bench_id, suite, repeats))
        if not run.correctness.ok:
            raise SuiteError(f"{bench_id} 参考运行正确性未通过：{run.correctness.basis}")
        if run.tier == "measured":
            checks = scorecard.run_checks(run.as_dict(),
                                          min_repeats_measured=suite.min_repeats_measured,
                                          cv_gate=suite.cv_gate)
            unstable = checks["invalid"] + checks["estimate"]
            if unstable:
                raise SuiteError(f"{bench_id} 参考运行不满足重复次数/CV 门，不能作为参考值："
                                 + "；".join(unstable[:3]))
        tiers.append(run.tier)
        benches[bench_id] = {
            "version": plugin.spec.version,
            "definition_sha256": plugin.spec.definition_sha256(),
            "metric": plugin.spec.primary_metric.name,
            "unit": plugin.spec.primary_metric.unit,
            "tier": run.tier,
            "cases": {c.case_id: round(c.median, 6) for c in run.cases},
            "cv": {c.case_id: round(c.cv, 6) for c in run.cases},
        }
    tier = scorecard.lowest_tier(tiers)
    return {
        "format": REFERENCE_FORMAT,
        "suite": suite.id,
        "suite_version": suite.version,
        "machine": machine.id,
        "placeholder": machine.placeholder or tier != "measured",
        "provenance": tier,
        "backend": backend.name,
        "created_utc": utc_now(),
        "akbench_version": __version__,
        "git_commit": git_commit(),
        "note": ("参考值由仿真生成，只用于开发期比值演示，不是正式参考机实测"
                 if tier != "measured" else "参考机实测"),
        "benchmarks": benches,
    }


def load_reference(suite: SuiteSpec) -> dict[str, Any]:
    if not suite.reference.is_file():
        raise SuiteError(f"参考文件不存在：{suite.reference}；"
                         f"先运行 akb suite reference {suite.id}")
    ref = json.loads(suite.reference.read_text(encoding="utf-8"))
    if ref.get("format") != REFERENCE_FORMAT or ref.get("suite") != suite.id:
        raise SuiteError(f"{suite.reference} 不是套件 {suite.id} 的参考文件")
    return ref


def reference_problems(suite: SuiteSpec, ref: dict[str, Any]) -> list[str]:
    reg = registry()
    problems = []
    if ref.get("suite_version") != suite.version:
        problems.append(f"参考值套件版本 {ref.get('suite_version')} ≠ {suite.version}")
    for bench_id in suite.benchmarks:
        entry = (ref.get("benchmarks") or {}).get(bench_id)
        if entry is None:
            problems.append(f"参考文件缺 benchmark {bench_id}")
            continue
        spec = reg.spec(bench_id)
        if entry.get("definition_sha256") != spec.definition_sha256():
            problems.append(f"{bench_id} 定义已变（definition_sha256 不符），参考值过期")
    return problems


# -- 套件运行 ------------------------------------------------------------------


def _score_runs(entries: list[dict[str, Any]], label: str) -> float | None:
    ratios = []
    for entry in entries:
        block = entry.get(label) or entry.get("base")
        if block is None or block.get("ratio") is None:
            return None
        ratios.append(block["ratio"])
    return scorecard.geomean(ratios) if ratios else None


def run_suite(suite: SuiteSpec, backend: Backend, machine: Machine, *,
              peak_dir: Path | None = None, repeats: int | None = None,
              fingerprint: dict[str, Any] | None = None) -> dict[str, Any]:
    reg = registry()
    ref = load_reference(suite)
    stale = reference_problems(suite, ref)
    if stale:
        raise SuiteError("参考值不可用：" + "；".join(stale)
                         + f"（重新生成：akb suite reference {suite.id}）")
    entries = []
    invalid: list[str] = []
    estimate: list[str] = []
    tiers: list[str] = []
    configs: dict[str, Any] = {}
    for bench_id in suite.benchmarks:
        plugin = reg.plugin(bench_id)
        spec = plugin.spec
        ref_cases = ref["benchmarks"][bench_id]["cases"]
        n = repeats_for(backend, bench_id, suite, repeats)
        entry: dict[str, Any] = {"id": bench_id, "version": spec.version, "kind": spec.kind,
                                 "domain": spec.domain, "phase": spec.phase,
                                 "definition_sha256": spec.definition_sha256(),
                                 "model": spec.model, "peak": None}
        plans = {"base": (plugin.default_config(machine), None)}
        peak_path = peak_config_path(peak_dir, bench_id)
        if peak_path is not None:
            plans["peak"] = (plugin.load_config(peak_path, machine), peak_path)
        for label, (config, source) in plans.items():
            errors = plugin.validate_config(config, machine)
            if errors:
                invalid.append(f"{bench_id}/{label}: 配置非法：{errors[:3]}")
                entry[label] = {"run": None, "ratio": None, "config_errors": errors[:20]}
                configs[f"{bench_id}.{label}"] = config
                continue
            try:
                run = plugin.run(backend, config, machine, repeats=n, label=label)
            except BenchmarkError as exc:
                raise SuiteError(str(exc)) from exc
            payload = run.as_dict()
            checks = scorecard.run_checks(payload, min_repeats_measured=suite.min_repeats_measured,
                                          cv_gate=suite.cv_gate)
            invalid.extend(checks["invalid"])
            estimate.extend(checks["estimate"])
            tiers.append(run.tier)
            ratios = None
            ratio = None
            if run.correctness.ok and run.cases:
                ratios = scorecard.case_ratios(spec.primary_metric, ref_cases, run.medians())
                ratio = scorecard.geomean(ratios.values())
            entry[label] = {"run": payload, "case_ratios": ratios, "ratio": ratio,
                            "config_file": paths.relative(source) if source else None}
            configs[f"{bench_id}.{label}"] = config
        entries.append(entry)

    tier = scorecard.lowest_tier(tiers)
    valid = not invalid
    score_class, reasons = scorecard.classify(
        valid=valid, tier=tier, reference=ref, estimate_reasons=sorted(set(estimate)),
        has_fingerprint=bool(fingerprint))
    has_peak = any(e.get("peak") for e in entries)
    scores = {
        "base": _score_runs(entries, "base") if valid else None,
        "peak": (_score_runs(entries, "peak") if valid and has_peak else None),
    }
    return {
        "format": RESULT_FORMAT,
        "created_utc": utc_now(),
        "suite": {"id": suite.id, "version": suite.version, "title": suite.title,
                  "definition_sha256": sha256_file(suite.path)},
        "machine": dict(machine.summary(), metadata_sha256=sha256_file(machine.metadata_path)),
        "backend": backend.describe(),
        "reference": {"path": paths.relative(suite.reference),
                      "sha256": sha256_file(suite.reference),
                      "machine": ref.get("machine"), "provenance": ref.get("provenance"),
                      "placeholder": ref.get("placeholder", True)},
        "akbench": {"version": __version__, "git_commit": git_commit()},
        "fingerprint": fingerprint,
        "rules": {"min_repeats_measured": suite.min_repeats_measured, "cv_gate": suite.cv_gate},
        "benchmarks": entries,
        "scores": scores,
        "tier": tier,
        "valid": valid,
        "invalid_reasons": invalid,
        "score_class": score_class,
        "reasons": reasons,
        "_configs": configs,
    }


__all__ = [
    "SpecError",
    "SuiteError",
    "build_reference",
    "load_reference",
    "reference_problems",
    "run_suite",
]
