"""套件层子命令：akb bench / akb suite（系统套件分，docs/suite-spec.md）。"""

from __future__ import annotations

import argparse
import json
import sys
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


def _ratios(result: dict[str, Any]) -> dict[str, float | None]:
    out: dict[str, float | None] = {"<suite base>": result["scores"]["base"]}
    for entry in result["benchmarks"]:
        out[entry["id"]] = (entry.get("base") or {}).get("ratio")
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
        status = "ok" if rel <= args.tolerance else "REGRESSION" if y < x else "CHANGED"
        failed |= status != "ok"
        print(f"{key:32s} {x:10.6f} -> {y:10.6f}  Δ={rel:.2e}  {status}")
    print("compare     : " + ("FAIL" if failed else "PASS"))
    return EXIT_FAIL if failed else 0
