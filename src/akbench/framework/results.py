"""结果包（docs/run-rules.md §5）：result.json + report.md + configs/ + SHA256SUMS。"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

CLASS_LABELS = {
    "official-candidate": "正式结果候选（仍需第三方复现）",
    "estimate": "估算（不可作为正式结果）",
    "invalid": "无效运行（不出分）",
}


def _fmt(x: float | None, digits: int = 3) -> str:
    return "—" if x is None else f"{x:.{digits}f}"


def render_markdown(result: dict[str, Any]) -> str:
    suite = result["suite"]
    lines = [
        f"# AKbench 套件结果：{suite['id']} v{suite['version']}",
        "",
        f"- 被测机器：`{result['machine']['id']}`（{result['machine']['provenance']}）",
        f"- 后端：`{result['backend']['name']}`；来源等级：**{result['tier']}**",
        f"- 参考值：`{result['reference']['path']}`（机器 {result['reference']['machine']}，"
        f"来源 {result['reference']['provenance']}"
        f"{'，占位' if result['reference'].get('placeholder') else ''}）",
        f"- 结果类别：**{CLASS_LABELS.get(result['score_class'], result['score_class'])}**",
        "",
        "| 套件分 | base | peak |",
        "|---|---:|---:|",
        f"| 几何平均 ratio | {_fmt(result['scores']['base'])} | {_fmt(result['scores']['peak'])} |",
        "",
        "ratio = 参考机主指标 / 被测机主指标（越小越好的指标），> 1 表示比参考机好。",
        "",
        "| benchmark | 域 | 类型 | 主指标 | base ratio | peak ratio | 来源 | 正确性 |",
        "|---|---|---|---|---:|---:|---|---|",
    ]
    for entry in result["benchmarks"]:
        base = entry.get("base") or {}
        peak = entry.get("peak") or {}
        run = base.get("run") or {}
        metric = run.get("metric", {})
        ok = (run.get("correctness") or {}).get("ok")
        lines.append(
            f"| `{entry['id']}` | {entry['domain']} | {entry['kind']} | "
            f"{metric.get('name', '?')} ({metric.get('unit', '')}) | {_fmt(base.get('ratio'))} | "
            f"{_fmt(peak.get('ratio')) if peak else '—'} | {run.get('tier', '?')} | "
            f"{'通过' if ok else '未通过'} |")
    lines += ["", "## 逐 case 主指标", ""]
    for entry in result["benchmarks"]:
        for label in ("base", "peak"):
            block = entry.get(label)
            if not block or not block.get("run"):
                continue
            run = block["run"]
            ratios = block.get("case_ratios") or {}
            lines += [f"### {entry['id']}（{label}）", "",
                      f"| case | 中位数 ({run['metric']['unit']}) | 样本数 | CV | ratio |",
                      "|---|---:|---:|---:|---:|"]
            for case in run["cases"]:
                lines.append(f"| {case['case_id']} | {case['median']:.4f} | "
                             f"{len(case['samples'])} | {case['cv']:.4f} | "
                             f"{_fmt(ratios.get(case['case_id']))} |")
            for note in run.get("notes") or []:
                lines.append(f"\n> {note}")
            lines.append("")
    if result.get("invalid_reasons"):
        lines += ["## 无效原因", ""] + [f"- {r}" for r in result["invalid_reasons"]] + [""]
    if result.get("reasons"):
        lines += ["## 不能作为正式结果的原因", ""] + [f"- {r}" for r in result["reasons"]] + [""]
    return "\n".join(lines) + "\n"


def write_package(result: dict[str, Any], out_root: Path, ts: str | None = None) -> Path:
    ts = ts or time.strftime("%Y%m%d-%H%M%S")
    configs = result.pop("_configs", {})
    out = Path(out_root) / f"{result['suite']['id']}-{result['machine']['id']}-{ts}"
    (out / "configs").mkdir(parents=True, exist_ok=True)
    config_hashes = {}
    for name, config in sorted(configs.items()):
        text = json.dumps(config, ensure_ascii=False, sort_keys=True, indent=1) + "\n"
        path = out / "configs" / f"{name}.json"
        path.write_text(text, encoding="utf-8")
        config_hashes[name] = hashlib.sha256(text.encode()).hexdigest()
    result["configs"] = config_hashes
    (out / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (out / "report.md").write_text(render_markdown(result), encoding="utf-8")
    sums = []
    for path in sorted(p for p in out.rglob("*") if p.is_file() and p.name != "SHA256SUMS"):
        sums.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  "
                    f"{path.relative_to(out)}")
    (out / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    return out
