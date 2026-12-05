"""套件计分（docs/suite-spec.md §2–§4，docs/run-rules.md §1–§3）：纯函数，审核复算共用。"""

from __future__ import annotations

import math
import statistics
from collections.abc import Iterable, Mapping
from typing import Any

from akbench.framework.spec import TIERS, MetricSpec


def geomean(values: Iterable[float]) -> float:
    xs = list(values)
    if not xs:
        raise ValueError("几何平均需要至少一个值")
    if any(x <= 0 for x in xs):
        raise ValueError(f"几何平均需要正数（收到 {xs}）")
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def case_ratios(metric: MetricSpec, reference: Mapping[str, float],
                medians: Mapping[str, float]) -> dict[str, float]:
    missing = sorted(set(medians) - set(reference))
    if missing:
        raise KeyError(f"参考值缺 case {missing}")
    return {cid: metric.ratio(float(reference[cid]), float(m)) for cid, m in medians.items()}


def lowest_tier(tiers: Iterable[str]) -> str:
    ranked = [TIERS.index(t) for t in tiers]
    return TIERS[min(ranked)] if ranked else TIERS[0]


def median(samples: list[float]) -> float:
    return float(statistics.median(samples))


def cv(samples: list[float]) -> float:
    if len(samples) < 2:
        return 0.0
    mean = statistics.mean(samples)
    return statistics.stdev(samples) / mean if mean > 0 else 0.0


def run_checks(run: Mapping[str, Any], *, min_repeats_measured: int,
               cv_gate: float) -> dict[str, Any]:
    """单个 benchmark 运行（BenchmarkRun.as_dict 形态）的规则判定。"""
    invalid: list[str] = []
    estimate: list[str] = []
    bench = run["benchmark"]
    if not run["correctness"]["ok"]:
        invalid.append(f"{bench}: 正确性未通过（{run['correctness']['basis']}）")
    if not run["cases"]:
        invalid.append(f"{bench}: 没有 case 结果")
    if run["tier"] == "measured":
        for case in run["cases"]:
            n = len(case["samples"])
            if n < min_repeats_measured:
                estimate.append(f"{bench}/{case['case_id']}: 重复 {n} 次 < {min_repeats_measured}")
            c = cv(case["samples"])
            if c > cv_gate:
                estimate.append(f"{bench}/{case['case_id']}: CV {c:.3f} > {cv_gate}")
    else:
        estimate.append(f"{bench}: 来源 {run['tier']}，不是 measured")
    return {"invalid": invalid, "estimate": estimate}


def classify(*, valid: bool, tier: str, reference: Mapping[str, Any],
             estimate_reasons: list[str], has_fingerprint: bool) -> tuple[str, list[str]]:
    """返回 (score_class, reasons)：invalid / estimate / official-candidate。"""
    if not valid:
        return "invalid", []
    reasons = list(estimate_reasons)
    if reference.get("provenance") != "measured":
        reasons.append(f"参考值来源 {reference.get('provenance')}，不是 measured")
    if reference.get("placeholder", True):
        reasons.append("参考机是占位（placeholder），不是选定的正式参考机")
    if not has_fingerprint:
        reasons.append("结果缺 SUT 指纹")
    if tier != "measured":
        reasons.insert(0, f"结果来源等级 {tier}（只有 measured 可进入正式结果）")
    return ("official-candidate" if not reasons else "estimate"), reasons
