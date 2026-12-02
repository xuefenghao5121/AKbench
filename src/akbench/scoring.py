"""SAP 与 PlanScore（workplan I5 T5.5，公式见 design.md §6.2）。

```
δ_c = 1 若全部 case 通过 golden 容差校验，否则 0
R(w,p) = median over cases [ tok/s(p) / tok/s(best_baseline, w) ]
SAP  = clamp(R / sap_cap, 0, 1)        # R=1 → 0.5；R ≥ sap_cap → 1.0
D    = clamp(累计决策延迟 / (端到端时延 × delay_budget_ratio), 0, 1)
PlanScore = δ_c · 100 · (w_performance · SAP − w_delay · D)
```

所有参数集中在 ScoringParams（Q6 初值，G0 裁决后只改配置不改代码）。
路径映射：workplan 写 metrics/scoring.py，src 布局下为本文件。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

#: 一个 case 的 tok/s 集合：{case_id: tok_s}
TokPerCase = dict[str, float]


@dataclass(frozen=True)
class ScoringParams:
    """SAP/PlanScore 参数（Q6 初值进代码，集中一处，G0 定稿后只改这里）。"""

    sap_cap: float = 2.0              # R ≥ 2.0 → SAP 1.0（暂定上限，量级参考 Bifocal 1.20–2.23×）
    w_performance: float = 0.9        # 权重提案 w_p
    w_delay: float = 0.1              # 权重提案 w_d
    delay_budget_ratio: float = 0.10  # 决策开销吃掉端到端 ≥10% 惩罚饱和

    def as_dict(self) -> dict:
        return asdict(self)


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def best_baseline(baselines: dict[str, TokPerCase]) -> tuple[str, float]:
    """返回中位 tok/s 最高的基线（分母必须唯一可复现）。"""
    if not baselines:
        raise ValueError("基线集合为空，无法取 best_baseline")
    medians = {name: _median(list(toks.values())) for name, toks in baselines.items()}
    name = max(medians, key=lambda n: (medians[n], n))
    return name, medians[name]


def revenue_ratio(plan_toks: TokPerCase, baselines: dict[str, TokPerCase]) -> tuple[float, str]:
    """R = median over cases [ tok/s(plan) / tok/s(best_baseline) ]，返回 (R, 基线名)。"""
    best_name, _ = best_baseline(baselines)
    denom = baselines[best_name]
    ratios = [plan_toks[cid] / denom[cid] for cid in sorted(plan_toks)]
    return _median(ratios), best_name


def sap(revenue: float, params: ScoringParams | None = None) -> float:
    params = params or ScoringParams()
    return _clamp(revenue / params.sap_cap, 0.0, 1.0)


def delay_penalty(decision_latency_ms: float | None, e2e_ms: float,
                  params: ScoringParams | None = None) -> float:
    """D ∈ [0,1]；决策延迟未测（None）时不惩罚（记 unmeasured，不当作 0 毫秒）。"""
    params = params or ScoringParams()
    if decision_latency_ms is None or e2e_ms <= 0:
        return 0.0
    return _clamp(decision_latency_ms / (e2e_ms * params.delay_budget_ratio), 0.0, 1.0)


def plan_score(delta_c: int, sap_value: float, delay: float,
               params: ScoringParams | None = None) -> float:
    params = params or ScoringParams()
    return float(delta_c) * 100.0 * (params.w_performance * sap_value - params.w_delay * delay)


def _median(values: Iterable[float]) -> float:
    xs = sorted(values)
    n = len(xs)
    if n == 0:
        raise ValueError("中位数输入为空")
    mid = n // 2
    return xs[mid] if n % 2 else (xs[mid - 1] + xs[mid]) / 2
