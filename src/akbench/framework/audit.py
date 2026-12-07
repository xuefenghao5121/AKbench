"""审核结果包：不重跑 benchmark，从样本、参考文件和配置副本复算（docs/run-rules.md §5）。

`akb audit <package>/result.json` 核对 SHA256SUMS、定义哈希、base/peak 配置、
逐 case 中位数、ratio、几何平均和 score_class。
记录与复算不一致，或这次运行本身无效，即 FAIL。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from akbench import __version__, paths
from akbench.framework import scorecard
from akbench.framework import suite as suite_mod
from akbench.framework.machine import load_machine
from akbench.framework.registry import load_suite, registry
from akbench.framework.spec import MetricSpec, SpecError

TOL_ABS = 1e-4


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _close(got: float, stored: float) -> bool:
    return abs(got - stored) <= max(TOL_ABS, 1e-6 * abs(stored))


def _canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False)


class AuditFailure(Exception):
    """结果包无法审核（缺文件、不是结果格式）。调用方把它当成 FAIL。"""


def _check_sums(package: Path, failures: list[str]) -> None:
    sums = package / "SHA256SUMS"
    if not sums.is_file():
        failures.append("缺少 SHA256SUMS")
        return
    listed: set[str] = set()
    for line in sums.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, _, rel = line.partition("  ")
        if not rel:
            failures.append(f"SHA256SUMS 行无法解析：{line}")
            continue
        listed.add(rel)
        target = package / rel
        if not target.is_file():
            failures.append(f"SHA256SUMS 列出的文件不存在：{rel}")
            continue
        got = _sha(target)
        if got != digest:
            failures.append(f"{rel} 的 sha256 与 SHA256SUMS 不符")
    present = {str(p.relative_to(package)) for p in package.rglob("*")
               if p.is_file() and p.name != "SHA256SUMS"}
    missing = present - listed
    if missing:
        failures.append(f"SHA256SUMS 未覆盖：{sorted(missing)}")


def _metric(run: dict[str, Any]) -> MetricSpec:
    metric = run["metric"]
    return MetricSpec(metric["name"], metric.get("unit", ""), metric.get("better", "lower"))


def audit(result_path: Path) -> dict[str, Any]:
    """审核一个结果包。返回 {status, failures, suite, scores, score_class}。"""
    result_path = Path(result_path)
    package = result_path.parent
    failures: list[str] = []
    if result_path.name != "result.json":
        failures.append("请把结果包里的 result.json 交给 audit")
    try:
        result = json.loads(result_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AuditFailure(f"读不到结果：{exc}") from exc
    if result.get("format") != suite_mod.RESULT_FORMAT:
        failures.append(f"format 应为 {suite_mod.RESULT_FORMAT}"
                        f"（收到 {result.get('format')!r}）")
        return _report(result_path, result, failures)

    _check_sums(package, failures)
    try:
        suite = load_suite(result["suite"]["id"])
        machine = load_machine(result["machine"]["id"])
        ref_rel = result["reference"]["path"]
        ref_path = Path(ref_rel) if Path(ref_rel).is_absolute() else paths.repo_root() / ref_rel
        ref = json.loads(ref_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, KeyError, SpecError) as exc:
        raise AuditFailure(f"结果包对不上当前仓库：{exc}") from exc

    if _sha(suite.path) != result["suite"].get("definition_sha256"):
        failures.append("套件定义哈希与当前 suites 文件不符")
    if _sha(ref_path) != result["reference"].get("sha256"):
        failures.append("参考文件 sha256 与结果记录不符")
    if ref_path.resolve() != suite.reference.resolve():
        failures.append(f"结果用的参考文件不是套件声明的 {suite.reference}")
    stale = suite_mod.reference_problems(suite, ref)
    if stale:
        failures.append("参考值与当前 benchmark 定义不一致：" + "；".join(stale))
    if _sha(machine.metadata_path) != result["machine"].get("metadata_sha256"):
        failures.append("机器 metadata 哈希与结果记录不符")
    if result.get("akbench", {}).get("version") != __version__:
        failures.append(f"结果由 akbench {result.get('akbench', {}).get('version')} 生成，"
                        f"当前是 {__version__}")
    rules = result.get("rules") or {}
    if rules.get("min_repeats_measured") != suite.min_repeats_measured:
        failures.append("结果记录的重复次数门与套件 run_rules 不符")
    if rules.get("cv_gate") != suite.cv_gate:
        failures.append("结果记录的 CV 门与套件 run_rules 不符")

    recorded = [e["id"] for e in result.get("benchmarks") or []]
    if len(recorded) != len(set(recorded)):
        failures.append("benchmark 结果有重复 id")
    extra = sorted(set(recorded) - set(suite.benchmarks))
    if extra:
        failures.append(f"结果含套件之外的 benchmark：{extra}")
    by_id = {e["id"]: e for e in result.get("benchmarks") or []}
    invalid: list[str] = []
    estimate: list[str] = []
    tiers: list[str] = []
    recomputed: list[dict[str, Any]] = []
    reg = registry()
    for bench_id in suite.benchmarks:
        entry = by_id.get(bench_id)
        if entry is None:
            invalid.append(f"结果缺 benchmark {bench_id}")
            failures.append(f"结果缺 benchmark {bench_id}")
            continue
        spec = reg.spec(bench_id)
        if entry.get("definition_sha256") != spec.definition_sha256():
            failures.append(f"{bench_id} 的定义哈希与当前 benchmark 不符")
        plugin = reg.plugin(bench_id)
        ref_cases = (ref.get("benchmarks") or {}).get(bench_id, {}).get("cases") or {}
        blocks: dict[str, float | None] = {}
        for label in ("base", "peak"):
            block = entry.get(label)
            if label == "peak" and not block:
                continue
            archived = package / "configs" / f"{bench_id}.{label}.json"
            if not archived.is_file():
                failures.append(f"缺少配置副本 configs/{bench_id}.{label}.json")
                continue
            config = json.loads(archived.read_text(encoding="utf-8"))
            errors = plugin.validate_config(config, machine)
            run = (block or {}).get("run") if isinstance(block, dict) else None
            if errors:
                if run is not None:
                    failures.append(f"{bench_id}/{label} 配置现在校验失败，但结果里有运行记录")
                invalid.append(f"{bench_id}/{label}: 配置非法")
                blocks[label] = None
                continue
            if run is None:
                failures.append(f"{bench_id}/{label} 配置合法，但结果没有运行记录")
                continue
            if label == "base":
                fresh = plugin.default_config(machine)
                key = "plan" if "plan" in fresh else "knobs"
                if _canonical(config.get(key)) != _canonical(fresh.get(key)):
                    failures.append(f"{bench_id} 的 base 配置与默认配置不一致")
            checks = scorecard.run_checks(
                run, min_repeats_measured=suite.min_repeats_measured, cv_gate=suite.cv_gate)
            invalid.extend(checks["invalid"])
            estimate.extend(checks["estimate"])
            tiers.append(run["tier"])
            medians = {}
            for case in run["cases"]:
                med = scorecard.median(case["samples"])
                if not _close(med, float(case["median"])):
                    failures.append(f"{bench_id}/{case['case_id']} 记录的中位数与样本不符")
                medians[case["case_id"]] = med
            ratio = None
            if run["correctness"]["ok"] and medians:
                ratios = scorecard.case_ratios(_metric(run), ref_cases, medians)
                ratio = scorecard.geomean(ratios.values())
                stored_cases = block.get("case_ratios") or {}
                for cid, value in ratios.items():
                    if cid not in stored_cases or not _close(value, float(stored_cases[cid])):
                        failures.append(f"{bench_id}/{label}/{cid} 的 case ratio 复算不符")
            stored_ratio = block.get("ratio")
            if ratio is None or stored_ratio is None:
                if ratio != stored_ratio:
                    failures.append(f"{bench_id}/{label} 的 ratio 有无与复算不符")
            elif not _close(ratio, float(stored_ratio)):
                failures.append(
                    f"{bench_id}/{label} 的 ratio 复算 {ratio:.6f} ≠ 记录 {stored_ratio}")
            blocks[label] = ratio
        recomputed.append(blocks)

    valid = not invalid
    if valid != bool(result.get("valid")):
        failures.append(f"valid 复算为 {valid}，记录为 {result.get('valid')}")
    tier = scorecard.lowest_tier(tiers)
    if tiers and tier != result.get("tier"):
        failures.append(f"来源等级复算为 {tier}，记录为 {result.get('tier')}")
    has_peak = any("peak" in b for b in recomputed)
    scores = {
        "base": _score(recomputed, "base") if valid else None,
        "peak": _score(recomputed, "peak") if valid and has_peak else None,
    }
    for label in ("base", "peak"):
        stored = (result.get("scores") or {}).get(label)
        got = scores[label]
        if got is None or stored is None:
            if got != stored:
                failures.append(f"套件分 {label} 有无与复算不符")
        elif not _close(got, float(stored)):
            failures.append(f"套件分 {label} 复算 {got:.6f} ≠ 记录 {stored}")
    score_class, _reasons = scorecard.classify(
        valid=valid, tier=tier if tiers else str(result.get("tier")), reference=ref,
        estimate_reasons=sorted(set(estimate)), has_fingerprint=bool(result.get("fingerprint")))
    if score_class != result.get("score_class"):
        failures.append(f"score_class 复算为 {score_class}，记录为 {result.get('score_class')}")
    if not valid:
        failures.extend(invalid[:20])
    return _report(result_path, result, failures, scores)


def _score(entries: list[dict[str, float | None]], label: str) -> float | None:
    ratios = []
    for entry in entries:
        if label in entry:
            value = entry[label]
        elif "base" in entry:
            value = entry["base"]
        else:
            return None
        if value is None:
            return None
        ratios.append(value)
    return scorecard.geomean(ratios) if ratios else None


def _report(result_path: Path, result: dict[str, Any], failures: list[str],
            scores: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "status": "PASS" if not failures else "FAIL",
        "result": str(result_path),
        "suite": (result.get("suite") or {}).get("id"),
        "scores": scores if scores is not None else result.get("scores"),
        "score_class": result.get("score_class"),
        "failures": failures,
    }
