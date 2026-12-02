"""I5 评分单测（T5.10）：SAP 锚点、δ_c 传播、延迟惩罚饱和、Q6 参数集中。"""

from __future__ import annotations

import pytest

from akbench.scoring import (
    ScoringParams,
    best_baseline,
    delay_penalty,
    plan_score,
    revenue_ratio,
    sap,
)


def test_sap_anchor_points() -> None:
    """R=1（等于最佳基线）→ 0.5；R≥cap → 1.0；R=0 → 0。"""
    assert sap(1.0) == pytest.approx(0.5)
    assert sap(2.0) == pytest.approx(1.0)
    assert sap(3.7) == pytest.approx(1.0)  # 饱和
    assert sap(0.0) == pytest.approx(0.0)
    assert sap(0.5) == pytest.approx(0.25)


def test_sap_cap_is_configurable() -> None:
    params = ScoringParams(sap_cap=4.0)
    assert sap(2.0, params) == pytest.approx(0.5)
    assert sap(4.0, params) == pytest.approx(1.0)


def test_delta_c_zero_zeroes_score() -> None:
    """δ_c=0（golden 失败）时快也是 0 分——快但错 = 0。"""
    assert plan_score(0, 1.0, 0.0) == 0.0


def test_plan_score_formula() -> None:
    params = ScoringParams()
    assert plan_score(1, 0.5, 0.0, params) == pytest.approx(100 * 0.9 * 0.5)
    assert plan_score(1, 0.5, 1.0, params) == pytest.approx(100 * (0.9 * 0.5 - 0.1))


def test_delay_penalty_saturation() -> None:
    params = ScoringParams()  # delay_budget_ratio = 0.10
    assert delay_penalty(0.0, 100.0, params) == pytest.approx(0.0)
    assert delay_penalty(5.0, 100.0, params) == pytest.approx(0.5)   # 5% 端到端
    assert delay_penalty(10.0, 100.0, params) == pytest.approx(1.0)  # 10% 饱和点
    assert delay_penalty(95.0, 100.0, params) == pytest.approx(1.0)  # 饱和封顶


def test_delay_penalty_none_means_unmeasured() -> None:
    """决策延迟未测（mock 记 null）不惩罚；是未测，不是 0 毫秒。"""
    assert delay_penalty(None, 100.0) == 0.0


def test_revenue_ratio_median_over_cases() -> None:
    baselines = {
        "pd": {"c1": 10.0, "c2": 20.0},     # median 15
        "af": {"c1": 30.0, "c2": 15.0},     # median 22.5 → best
    }
    plan_toks = {"c1": 45.0, "c2": 30.0}
    r, best = revenue_ratio(plan_toks, baselines)
    assert best == "af"
    assert r == pytest.approx(1.75)  # median([45/30, 30/15])


def test_best_baseline_tiebreak_is_deterministic() -> None:
    baselines = {
        "pd": {"c1": 10.0},
        "af": {"c1": 10.0},
    }
    name, median = best_baseline(baselines)
    assert median == 10.0
    assert name == "pd"  # 平手按名字序，保证分母可复现


def test_params_dataclass_is_the_single_knob() -> None:
    """Q6：G0 改参数只动 ScoringParams，不动公式代码。"""
    p = ScoringParams(sap_cap=3.0, w_performance=0.8, w_delay=0.2, delay_budget_ratio=0.05)
    d = p.as_dict()
    assert d == {"sap_cap": 3.0, "w_performance": 0.8, "w_delay": 0.2,
                 "delay_budget_ratio": 0.05}
