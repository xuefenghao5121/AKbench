"""分阶段评测报告：构建、自校验、落盘（workplan I5 T5.6）。

命名沿用 cann-bench 规范：`akb_{correctness,performance,final}_eval_<ts>.{json,md}`。
JSON 写盘前必须先通过报告自身的 JSON Schema（schemas/report.schema.json）。
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import jsonschema

from akbench import __version__

SCHEMA_VERSION = "0.1.0"
REPORT_SCHEMA_PATH = Path(__file__).parent / "schemas" / "report.schema.json"


class ReportError(ValueError):
    """报告结构不合法（schema 自校验失败）——生成器 bug，宁可炸也不写坏报告。"""


def timestamp() -> str:
    return time.strftime("%Y%m%d-%H%M%S")


def validate_payload(payload: dict[str, Any]) -> None:
    schema = json.loads(REPORT_SCHEMA_PATH.read_text(encoding="utf-8"))
    validator = jsonschema.Draft7Validator(schema)
    errors = sorted(validator.iter_errors(payload), key=lambda e: list(e.absolute_path))
    if errors:
        detail = "; ".join(f"{'.'.join(str(p) for p in e.absolute_path) or '<root>'}: {e.message}"
                           for e in errors[:5])
        raise ReportError(f"{payload.get('stage')} 报告未过自校验 schema：{detail}")


def write_report(out_dir: Path, stage: str, ts: str, payload: dict[str, Any],
                 markdown: str) -> tuple[Path, Path]:
    """自校验通过后写 `akb_<stage>_eval_<ts>.{json,md}`，返回两个路径。"""
    validate_payload(payload)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"akb_{stage}_eval_{ts}.json"
    md_path = out_dir / f"akb_{stage}_eval_{ts}.md"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n",
                         encoding="utf-8")
    md_path.write_text(markdown, encoding="utf-8")
    return json_path, md_path


def _base(stage: str, plan_label: str | None, workload_name: str,
          synthetic: bool) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "stage": stage,
        "synthetic": synthetic,
        "plan": plan_label,
        "workload": workload_name,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "akbench_version": __version__,
    }


def build_correctness(plan_label: str | None, workload_name: str,
                      validation: dict[str, Any], golden: dict[str, Any],
                      synthetic: bool = True) -> dict[str, Any]:
    payload = _base("correctness", plan_label, workload_name, synthetic)
    payload["verdict"] = "accepted" if validation["ok"] else "rejected"
    payload["validation"] = validation
    payload["golden"] = golden
    return payload


def build_performance(plan_label: str | None, workload_name: str,
                      fingerprint: dict[str, Any], cases: list[dict[str, Any]],
                      summary: dict[str, Any], synthetic: bool = True) -> dict[str, Any]:
    payload = _base("performance", plan_label, workload_name, synthetic)
    payload["verdict"] = "measured (synthetic)" if synthetic else "measured"
    payload["fingerprint"] = fingerprint
    payload["cases"] = cases
    payload["summary"] = summary
    return payload


def build_final(plan_label: str | None, workload_name: str, score: dict[str, Any],
                notes: list[str], synthetic: bool = True) -> dict[str, Any]:
    payload = _base("final", plan_label, workload_name, synthetic)
    payload["verdict"] = "scored"
    payload["score"] = score
    payload["notes"] = notes
    return payload


# -- markdown 渲染 ---------------------------------------------------------


def render_correctness_md(payload: dict[str, Any]) -> str:
    v = payload["validation"]
    g = payload["golden"]
    lines = [
        f"# akb correctness eval — {payload['plan']}",
        "",
        f"- workload: `{payload['workload']}`  verdict: **{payload['verdict']}**"
        f"  synthetic: {payload['synthetic']}",
        f"- 校验（语法 + R1–R5）：{'OK' if v['ok'] else 'REJECTED'}",
    ]
    lines.extend(f"  - syntax: {e}" for e in v.get("syntax_errors", []))
    lines.extend(f"  - semantic: {e}" for e in v.get("semantic_errors", []))
    lines.append(f"- golden：声明 {g['declared']} / 通过 {g['passed']} / 失败 {g['failed']}"
                 f"（容差 {g.get('tolerance', {})}，{g.get('q4_status', '')}）")
    for case in g.get("cases", []):
        diff = case.get("max_abs_diff")
        suffix = f"（max |Δ| = {diff}）" if diff is not None else ""
        lines.append(f"  - {case['case_id']}: {case['status']}{suffix}")
    return "\n".join(lines) + "\n"


def render_decode_comparison(comparison: dict[str, Any]) -> str:
    baseline = comparison["baseline"]
    lines = [
        "仿真解码对比（非真机实测；TPOT 越低越好，加速比 > 1 表示比基线快）",
        "",
        f"| 用例 | 上下文长度 | 批大小 | 方案 TPOT (ms) | {baseline} TPOT (ms) | 加速比 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for case in comparison["cases"]:
        lines.append(
            f"| {case['case_id']} | {case['seq_len']} | {case['batch']} "
            f"| {case['plan_tpot_ms']:.3f} | {case['baseline_tpot_ms']:.3f} "
            f"| {case['speedup']:.3f}× |")
    return "\n".join(lines)


def render_performance_md(payload: dict[str, Any]) -> str:
    fp = payload["fingerprint"]
    host_sim = fp.get("adapter") == "host-sim"
    sim_note = ("- **评分时间线 synthetic: true（host-sim 逐 op 仿真）；"
                "host_measured 为主机段墙钟实测，M1 前只展示不入分**"
                if host_sim else
                "- **全部数字 synthetic: true（mock 解析模型，非真机实测）**")
    s = payload.get("summary", {})
    lines = [
        f"# akb performance eval — {payload['plan']}",
        "",
        f"- workload: `{payload['workload']}`  adapter: {fp['adapter']}"
        f"  host: {fp['host_arch']}",
        f"- metadata provenance: {fp['metadata_provenance']}",
        sim_note,
        "",
    ]
    if "decode_comparison" in s:
        lines.extend([f"## {render_decode_comparison(s['decode_comparison'])}", ""])
    lines.extend([
        "| case | seq | batch | tok/s | TPOT ms | util NPU | util CPU |",
        "|---|---|---|---|---|---|---|",
    ])
    for c in payload["cases"]:
        u = c.get("utilization", {})
        lines.append(f"| {c['case_id']} | {c['seq_len']} | {c['batch']} | {c['tok_s']} "
                     f"| {c['tpot_ms']} | {u.get('npu_hbm')} | {u.get('cpu_ddr')} |")
    if s:
        lines.append("")
        lines.append(f"- 中位 tok/s：{s.get('median_tok_s')}")
    if host_sim and payload["cases"] and payload["cases"][0].get("host_measured"):
        lines.extend([
            "",
            "## 主机段实测（wall clock，不入评分）",
            "",
            "| case | dispatch ms | recycle ms | simulate wall ms | host total ms | CV | repeats |",
            "|---|---|---|---|---|---|---|",
        ])
        for c in payload["cases"]:
            h = c["host_measured"]
            lines.append(
                f"| {c['case_id']} | {h['dispatch_ms']} | {h['recycle_ms']} "
                f"| {h['simulate_wall_ms']} | {h['host_total_ms']} | {h['cv']} "
                f"| {h['repeats']} |")
        d = payload["cases"][0].get("device_simulated") or {}
        lines.extend([
            "",
            f"- 设备段仿真事件：compute={d.get('compute_events')} "
            f"transfer={d.get('transfer_events')} overlap={d.get('overlap_enabled')}"
            f" provisional={d.get('provisional')}",
        ])
    return "\n".join(lines) + "\n"


def render_final_md(payload: dict[str, Any]) -> str:
    s = payload["score"]
    lines = [
        f"# akb final eval — {payload['plan']}",
        "",
        f"- workload: `{payload['workload']}`  synthetic: {payload['synthetic']}",
        "",
        "| 基线 | 中位 tok/s |",
        "|---|---|",
    ]
    for name in sorted(s["baseline_medians"]):
        lines.append(f"| {name} | {s['baseline_medians'][name]:.3f} |")
    if s["delay_measured"]:
        delay_text = f"{s['decision_latency_ms']} ms"
    else:
        delay_text = "未测（mock 记 null）"
    lines.extend([
        "",
        f"- 方案中位 tok/s：**{s['plan_median_tok_s']:.3f}**"
        f"（best baseline: {s['best_baseline']}）",
        f"- R = {s['revenue_ratio']:.4f} → SAP = {s['sap']:.4f}"
        f"（cap {s['params']['sap_cap']}）",
        f"- δ_c = {s['delta_c']}（golden 声明 {s['golden_declared']} 个）"
        f"；D = {s['delay_penalty']:.4f}（决策延迟 {delay_text}）",
        f"- **PlanScore = {s['plan_score']:.2f}**"
        f"（w_p {s['params']['w_performance']} / w_d {s['params']['w_delay']}）",
        "",
    ])
    lines.extend(f"- note: {n}" for n in payload.get("notes", []))
    return "\n".join(lines) + "\n"
