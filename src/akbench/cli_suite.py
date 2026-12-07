"""套件层子命令：akb bench / akb suite（系统套件分，docs/suite-spec.md）。"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from akbench.framework.machine import DEFAULT_MACHINE

EXIT_FAIL = 1


def _add_backend_args(p: argparse.ArgumentParser, default: str = "host-sim") -> None:
    p.add_argument("--backend", default=default,
                   help="host-sim | mock | cpu-native | external-cmd | vllm-ascend | torch-npu")
    p.add_argument("--machine", default=DEFAULT_MACHINE,
                   help=f"机器描述 machines/<id>.yaml 或文件路径（默认 {DEFAULT_MACHINE}）")
    p.add_argument("--measure-cmd", default=None,
                   help="external-cmd / vllm-ascend / torch-npu 的测量命令")
    p.add_argument("--calibration", type=Path, action="append", default=None,
                   help="host-sim 校准文件（akb calibrate import 产出，可多次给）")
    p.add_argument("--repeats", type=int, default=None,
                   help="measured 后端每 case 重复次数（默认按套件运行规则）")


def add_parsers(sub: argparse._SubParsersAction) -> None:
    audit = sub.add_parser("audit", help="审核结果包：复算 ratio，核对哈希与运行规则")
    audit.add_argument("result", type=Path, help="结果包中的 result.json")
    bench = sub.add_parser("bench", help="单个 benchmark：列表 / 详情 / 运行 / 生成 golden")
    bsub = bench.add_subparsers(dest="bench_command", metavar="<action>")
    blist = bsub.add_parser("list", help="列出注册的 benchmark")
    blist.add_argument("--json", action="store_true")
    bshow = bsub.add_parser("show", help="查看 benchmark 声明")
    bshow.add_argument("id")
    brun = bsub.add_parser("run", help="运行一个 benchmark（base 或 --config 指定的 peak）")
    brun.add_argument("id")
    brun.add_argument("--config", type=Path, default=None, help="peak 配置文件")
    brun.add_argument("--json", action="store_true")
    _add_backend_args(brun)
    bgold = bsub.add_parser("golden", help="agentic 类：用 base 配置生成 golden.json")
    bgold.add_argument("id")

    suite = sub.add_parser("suite", help="套件：列表 / 运行出分 / 生成参考值 / 报告 / 回归对比")
    ssub = suite.add_subparsers(dest="suite_command", metavar="<action>")
    ssub.add_parser("list", help="列出套件")
    srun = ssub.add_parser("run", help="运行套件并写出结果包")
    srun.add_argument("suite")
    srun.add_argument("--peak-dir", type=Path, default=None,
                      help="peak 配置目录：<benchmark-id>.json|yaml")
    srun.add_argument("-o", "--out", type=Path, default=Path("results"))
    srun.add_argument("--no-fingerprint", action="store_true",
                      help="不采集 akb doctor 指纹（结果无法成为正式结果）")
    srun.add_argument("--json", action="store_true", help="以 JSON 打印 result 摘要")
    _add_backend_args(srun)
    sref = ssub.add_parser("reference", help="用 base 配置在参考机上生成参考值文件")
    sref.add_argument("suite")
    sref.add_argument("-o", "--output", type=Path, default=None,
                      help="输出文件（默认写套件声明的 reference 路径）")
    _add_backend_args(sref)
    srep = ssub.add_parser("report", help="打印结果包的人读报告")
    srep.add_argument("result", type=Path)
    tune = sub.add_parser("tune", help="调度调优层：外部调度器子进程多轮迭代（akb-scheduler/0.1）")
    tune.add_argument("id", help="graph 类 benchmark id")
    tune.add_argument("--scheduler", required=True, help="调度器命令（stdin 请求 / stdout plan）")
    tune.add_argument("--rounds", type=int, default=2)
    tune.add_argument("--timeout", type=float, default=120.0, help="单轮调度器超时秒数")
    tune.add_argument("-o", "--out", type=Path, default=None, help="轮次归档目录")
    _add_backend_args(tune)

    cal = sub.add_parser("calibrate", help="校准：真机样本采集 / 拟合 host-sim 系数")
    csub = cal.add_subparsers(dest="calibrate_command", metavar="<action>")
    cmeas = csub.add_parser("measure", help="在目标机上跑拟合集 + 留出集，写样本文件")
    cmeas.add_argument("id")
    cmeas.add_argument("-o", "--output", type=Path, required=True)
    _add_backend_args(cmeas, default="external-cmd")
    cimp = csub.add_parser("import", help="样本文件 → 校准文件（拟合 k，判定校准门）")
    cimp.add_argument("samples", type=Path)
    cimp.add_argument("--benchmark", default=None, help="默认取样本文件中的 benchmark")
    cimp.add_argument("--machine", default=None, help="默认取样本文件中的 machine")
    cimp.add_argument("-o", "--output", type=Path, required=True)

    scmp = ssub.add_parser("compare", help="回归对比：两个结果的套件分与逐 benchmark ratio")
    scmp.add_argument("baseline", type=Path)
    scmp.add_argument("candidate", type=Path)
    scmp.add_argument("--tolerance", type=float, default=1e-6,
                      help="允许的相对偏差（默认 1e-6，仿真确定性）")


def _backend(args: argparse.Namespace, machine):
    from akbench.framework.backends import create_backend, load_calibrations

    return create_backend(args.backend, machine, measure_cmd=args.measure_cmd,
                          calibrations=load_calibrations(args.calibration))


def _errors():
    from akbench.framework.backends import BackendError
    from akbench.framework.plugin import BenchmarkError
    from akbench.framework.spec import SpecError
    from akbench.framework.suite import SuiteError
    from akbench.workload import WorkloadError

    return (BackendError, BenchmarkError, SpecError, SuiteError, WorkloadError, OSError,
            json.JSONDecodeError, KeyError)


def cmd_audit(args: argparse.Namespace) -> int:
    from akbench.framework.audit import AuditFailure, audit

    try:
        report = audit(args.result)
    except (AuditFailure, *_errors()) as exc:
        print(f"audit FAIL: {exc}", file=sys.stderr)
        return EXIT_FAIL
    print(f"audit       : {report['status']}")
    print(f"suite       : {report['suite']}  class={report['score_class']}")
    scores = report.get("scores") or {}
    if scores.get("base") is not None:
        print(f"score base  : {scores['base']:.4f}")
    for item in report["failures"][:20]:
        print(f"  - {item}")
    return 0 if report["status"] == "PASS" else EXIT_FAIL


def cmd_bench(args: argparse.Namespace) -> int:
    from akbench.framework.machine import load_machine
    from akbench.framework.registry import registry

    try:
        reg = registry()
        if args.bench_command == "list":
            specs = [reg.spec(i).summary() for i in reg.ids()]
            if args.json:
                print(json.dumps(specs, ensure_ascii=False, indent=2))
                return 0
            for s in specs:
                m = s["primary_metric"]
                print(f"{s['id']:30s} v{s['version']:6s} {s['domain']} {s['kind']:8s} "
                      f"{s['phase']:8s} {m['name']} ({m['unit']}, {m['better']} is better)")
            return 0
        if args.bench_command == "show":
            spec = reg.spec(args.id)
            out = spec.summary()
            out["definition_sha256"] = spec.definition_sha256()
            print(json.dumps(out, ensure_ascii=False, indent=2))
            return 0
        machine = load_machine(args.machine)
        plugin = reg.plugin(args.id)
        if args.bench_command == "golden":
            from akbench.framework.backends import CpuNativeBackend

            if not hasattr(plugin, "write_golden"):
                print(f"{args.id} 不是 agentic 类，没有 golden 生成器", file=sys.stderr)
                return EXIT_FAIL
            path = plugin.write_golden(CpuNativeBackend(machine), machine)
            print(f"golden      : {path}（请人工复核后提交）")
            return 0
        backend = _backend(args, machine)
        from akbench.framework.suite import repeats_for, run_config

        label = "base"
        config = plugin.default_config(machine)
        if args.config is not None:
            label = "peak"
            config = plugin.load_config(args.config, machine)
        run = run_config(plugin, backend, machine, config, label,
                         repeats_for(backend, args.id, None, args.repeats))
    except _errors() as exc:
        print(f"bench error: {exc}", file=sys.stderr)
        return EXIT_FAIL
    payload = run.as_dict()
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        metric = payload["metric"]
        print(f"benchmark   : {payload['benchmark']} v{payload['version']} ({label})")
        print(f"backend     : {payload['backend']}  tier={payload['tier']}  machine={machine.id}")
        print(f"correctness : {'OK' if payload['correctness']['ok'] else 'FAILED'}"
              f"（{payload['correctness']['basis']}）")
        for err in payload["correctness"]["errors"][:5]:
            print(f"  - {err}")
        for case in payload["cases"]:
            print(f"  {case['case_id']:12s} {metric['name']} = {case['median']:.4f} "
                  f"{metric['unit']}  (n={len(case['samples'])}, cv={case['cv']:.4f})")
        for note in payload["notes"]:
            print(f"note        : {note}")
    return 0 if run.correctness.ok else EXIT_FAIL


def _print_summary(result: dict[str, Any], out_dir: Path | None) -> None:
    scores = result["scores"]
    print(f"suite       : {result['suite']['id']} v{result['suite']['version']}")
    print(f"machine     : {result['machine']['id']}  backend={result['backend']['name']}  "
          f"tier={result['tier']}")
    for entry in result["benchmarks"]:
        base = entry.get("base") or {}
        peak = entry.get("peak") or {}
        tier = (base.get("run") or {}).get("tier", "?")
        ratio = base.get("ratio")
        line = f"  {entry['id']:30s} base ratio = {ratio:.4f}" if ratio is not None else \
            f"  {entry['id']:30s} base ratio = —"
        if peak:
            pr = peak.get("ratio")
            line += f"  peak ratio = {pr:.4f}" if pr is not None else "  peak ratio = —"
        print(f"{line}  [{tier}]")
    base = scores["base"]
    print(f"score base  : {base:.4f}" if base is not None else "score base  : —（无效运行）")
    if scores["peak"] is not None:
        print(f"score peak  : {scores['peak']:.4f}")
    print(f"class       : {result['score_class']}")
    for reason in result["invalid_reasons"][:10]:
        print(f"  invalid   : {reason}")
    for reason in result["reasons"][:10]:
        print(f"  why       : {reason}")
    if out_dir is not None:
        print(f"result      : {out_dir / 'result.json'}")
        print(f"report      : {out_dir / 'report.md'}")


def cmd_suite(args: argparse.Namespace) -> int:
    from akbench.framework import results as results_mod
    from akbench.framework import suite as suite_mod
    from akbench.framework.machine import load_machine
    from akbench.framework.registry import load_suite, suite_ids

    try:
        if args.suite_command == "list":
            for sid in suite_ids():
                s = load_suite(sid)
                print(f"{s.id:14s} v{s.version:5s} {s.domain:2s} {', '.join(s.benchmarks)}")
            return 0
        if args.suite_command == "report":
            result = json.loads(args.result.read_text(encoding="utf-8"))
            print(results_mod.render_markdown(result), end="")
            return 0
        if args.suite_command == "compare":
            return _compare(args)
        suite = load_suite(args.suite)
        machine = load_machine(args.machine)
        backend = _backend(args, machine)
        if args.suite_command == "reference":
            ref = suite_mod.build_reference(suite, backend, machine, args.repeats)
            out = args.output or suite.reference
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(ref, ensure_ascii=False, indent=1) + "\n",
                           encoding="utf-8")
            print(f"reference   : {out}（machine={machine.id}, provenance={ref['provenance']}，"
                  f"placeholder={ref['placeholder']}）")
            for bench_id, entry in ref["benchmarks"].items():
                print(f"  {bench_id:30s} " + "  ".join(
                    f"{cid}={v:.4f}" for cid, v in entry["cases"].items()))
            return 0
        fingerprint = None
        if not args.no_fingerprint:
            from akbench import doctor

            fingerprint = doctor.collect()
        result = suite_mod.run_suite(suite, backend, machine, peak_dir=args.peak_dir,
                                     repeats=args.repeats, fingerprint=fingerprint)
        out_dir = results_mod.write_package(result, args.out)
    except _errors() as exc:
        print(f"suite error: {exc}", file=sys.stderr)
        return EXIT_FAIL
    if args.json:
        print(json.dumps({k: result[k] for k in ("scores", "tier", "score_class", "reasons",
                                                  "invalid_reasons")},
                         ensure_ascii=False, indent=2))
    else:
        _print_summary(result, out_dir)
    return 0 if result["valid"] else EXIT_FAIL


def cmd_tune(args: argparse.Namespace) -> int:
    from akbench.framework import tuning
    from akbench.framework.machine import load_machine
    from akbench.framework.registry import registry

    try:
        machine = load_machine(args.machine)
        backend = _backend(args, machine)
        plugin = registry().plugin(args.id)
        out = args.out or Path("results") / f"tune-{args.id}-{time.strftime('%Y%m%d-%H%M%S')}"
        summary = tuning.run_tuning(plugin, backend, machine, args.scheduler,
                                    rounds=args.rounds, timeout_s=args.timeout, out_dir=out)
    except (*_errors(), tuning.TuningError) as exc:
        print(f"tune error: {exc}", file=sys.stderr)
        return EXIT_FAIL
    print(f"benchmark   : {args.id}  machine={machine.id}  backend={backend.name}")
    print(f"scheduler   : {args.scheduler}")
    for r in summary["rounds"]:
        head = (f"round {r['round']}     : {r['verdict']:8s} "
                f"decision {r['decision_latency_ms']:.1f} ms (bench 外部计时)")
        print(head)
        if r["verdict"] != "accepted":
            for err in r["errors"][:3]:
                print(f"  - {err}")
            continue
        for c in r["cases"]:
            print(f"  {c['case_id']:12s} TPOT {c['tpot_ms']:.3f} ms  vs "
                  f"{r['reference_baseline']} {c['baseline_tpot_ms']:.3f} ms  "
                  f"speedup {c['speedup_vs_reference_baseline']:.3f}x")
        print(f"  SAP {r['sap']}  PlanScore {r['plan_score']}  D {r['delay_penalty']}")
    print(f"best round  : {summary['best_round']}")
    print(f"archive     : {summary['out_dir']}/summary.json")
    accepted = any(r["verdict"] == "accepted" for r in summary["rounds"])
    return 0 if accepted else EXIT_FAIL


def cmd_calibrate(args: argparse.Namespace) -> int:
    from akbench.framework import calibration
    from akbench.framework.machine import load_machine
    from akbench.framework.registry import registry

    if args.calibrate_command not in ("measure", "import"):
        print("用法：akb calibrate measure|import ...", file=sys.stderr)
        return EXIT_FAIL
    try:
        if args.calibrate_command == "measure":
            machine = load_machine(args.machine)
            plugin = registry().plugin(args.id)
            doc = calibration.measure(plugin, _backend(args, machine), machine,
                                      repeats=args.repeats or 3)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(calibration.dumps(doc), encoding="utf-8")
            configs = sorted({r["config"] for r in doc["records"]})
            print(f"samples     : {args.output}（{len(doc['records'])} 条，配置 {len(configs)} 个，"
                  f"machine={machine.id}, backend={doc['backend']}）")
            return 0
        samples = json.loads(args.samples.read_text(encoding="utf-8"))
        bench_id = args.benchmark or samples.get("benchmark")
        machine = load_machine(args.machine or samples.get("machine") or DEFAULT_MACHINE)
        plugin = registry().plugin(bench_id)
        record = calibration.fit(plugin, machine, samples, samples_path=args.samples)
    except (*_errors(), calibration.CalibrationError) as exc:
        print(f"calibrate error: {exc}", file=sys.stderr)
        return EXIT_FAIL
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(calibration.dumps(record), encoding="utf-8")
    hold = record["holdout"]
    rho = record["spearman"]["mean"]
    print(f"benchmark   : {record['benchmark']}  machine={record['machine']}  "
          f"dimension={record['dimension']}")
    print(f"scale k     : {record['scale']:.4f}（拟合集 {record['fit']['points']} 点："
          f"{', '.join(record['fit']['configs'])}）")
    print(f"holdout     : {hold['points']} 点  MAPE = "
          + (f"{hold['mape']:.2%}" if hold["mape"] is not None else "—")
          + f"（门限 ≤ {record['gate_thresholds']['mape_max']:.0%}）")
    print("spearman    : " + (f"{rho:.3f}" if rho is not None else "—")
          + f"（门限 ≥ {record['gate_thresholds']['spearman_min']}，按 case 平均）")
    print(f"gate        : {record['gate']}")
    for reason in record["gate_reasons"]:
        print(f"  - {reason}")
    print(f"calibration : {args.output}")
    return 0 if record["gate"] == "passed" else EXIT_FAIL


def _ratios(result: dict[str, Any]) -> dict[str, float | None]:
    out: dict[str, float | None] = {"<suite base>": result["scores"]["base"]}
    for entry in result["benchmarks"]:
        base = entry.get("base") or {}
        out[entry["id"]] = base.get("ratio")
        for case in (base.get("run") or {}).get("cases") or []:
            out[f"{entry['id']}/{case['case_id']}"] = case["median"]
    return out


def _compare(args: argparse.Namespace) -> int:
    a = json.loads(args.baseline.read_text(encoding="utf-8"))
    b = json.loads(args.candidate.read_text(encoding="utf-8"))
    ra, rb = _ratios(a), _ratios(b)
    failed = False
    for key in sorted(set(ra) | set(rb)):
        x, y = ra.get(key), rb.get(key)
        if x is None or y is None:
            status = "MISSING" if (x is None) != (y is None) else "same"
            failed |= status == "MISSING"
            print(f"{key:32s} {x!s:>10} -> {y!s:>10}  {status}")
            continue
        rel = abs(y - x) / abs(x) if x else abs(y - x)
        status = "ok" if rel <= args.tolerance else "CHANGED"
        failed |= status != "ok"
        print(f"{key:32s} {x:10.6f} -> {y:10.6f}  Δ={rel:.2e}  {status}")
    print("compare     : " + ("FAIL" if failed else "PASS"))
    return EXIT_FAIL if failed else 0
