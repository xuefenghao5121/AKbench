"""akb 命令行入口。

子命令随迭代逐个落地：I1 doctor / I2 workload / I3 plan / I4 baseline / I5 run。
未实现的子命令统一打印"未实现"并返回退出码 2。
"""

import argparse
import json
import sys
from pathlib import Path

from akbench import __version__

#: 占位子命令的统一退出码（与 workplan I0 验收标准一致）
NOT_IMPLEMENTED_EXIT = 2

#: 子命令清单：名称 -> (帮助文本, 落地迭代；None 表示已实现)
SUBCOMMANDS: dict[str, tuple[str, str | None]] = {
    "doctor": ("环境自检：硬件指纹采集，可选与 metadata 参考文件比对", None),
    "workload": ("workload 加载、校验与展示", None),
    "plan": ("调度方案校验（语法 + 语义）", None),
    "baseline": ("静态基线方案生成（pd / af / pd_linear）", None),
    "run": ("评测调度方案（支持 --host-sim / --mock）", None),
    "bench": ("单个 benchmark：列表 / 详情 / 运行", None),
    "suite": ("套件：运行出分 / 参考值 / 报告 / 回归对比", None),
    "tune": ("调度调优层：外部调度器多轮迭代", None),
    "calibrate": ("校准：真机样本采集 / 拟合 host-sim 系数并判定校准门", None),
    "audit": ("审核结果包：从样本复算 ratio，核对哈希与运行规则", None),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="akb", description="a+k-bench 命令行工具")
    parser.add_argument("--version", action="version", version=f"akbench {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="<command>")
    doctor = sub.add_parser("doctor", help=SUBCOMMANDS["doctor"][0])
    doctor.add_argument("--json", action="store_true", help="以 JSON 输出指纹")
    doctor.add_argument(
        "--reference",
        type=Path,
        default=None,
        help="metadata 参考文件（hw-*.json），漂移返回退出码 1",
    )
    doctor.add_argument("--backfill", type=Path, default=None,
                        help="用本机指纹回填该 metadata 文件（需配合 --out）")
    doctor.add_argument("--out", type=Path, default=None, help="--backfill 的输出文件")

    workload = sub.add_parser("workload", help=SUBCOMMANDS["workload"][0])
    workload.add_argument("workload_command", choices=["show", "validate"], nargs="?",
                          default="show", help="show（默认）/ validate")
    workload.add_argument("name", nargs="?", default="moe-offload",
                          help="workload 名称或目录（默认 moe-offload）")
    workload.add_argument("--json", action="store_true", help="以 JSON 输出摘要")
    workload.add_argument("--root", type=Path, default=Path("workloads"),
                          help="workload 根目录（默认 ./workloads）")

    plan = sub.add_parser("plan", help=SUBCOMMANDS["plan"][0])
    plan_sub = plan.add_subparsers(dest="plan_command", metavar="<action>")
    validate = plan_sub.add_parser("validate", help="校验一份方案 JSON（语法 + R1–R5）")
    validate.add_argument("file", type=Path)
    validate.add_argument("--workload", default="moe-offload")
    validate.add_argument("--root", type=Path, default=Path("workloads"))
    validate.add_argument(
        "--metadata", type=Path, default=Path("workloads/metadata/hw-910b_kp920.json"))
    validate.add_argument("--kernels", type=Path, default=Path("kernels/frozen.lock.json"))
    validate.add_argument("--json", action="store_true", help="以 JSON 输出校验报告")

    baseline = sub.add_parser("baseline", help=SUBCOMMANDS["baseline"][0])
    baseline_sub = baseline.add_subparsers(dest="baseline_command", metavar="<action>")
    bgen = baseline_sub.add_parser("gen", help="生成基线方案 JSON（写出前自动过 R1–R5 校验）")
    bgen.add_argument("name",
                      help="基线名（由声明该 workload 的 benchmark 提供，如 pd / af / pd_linear）")
    bgen.add_argument("--workload", default="moe-offload")
    bgen.add_argument("-o", "--output", type=Path, default=None,
                      help="输出文件（缺省时方案 JSON 打到 stdout）")
    bgen.add_argument("--root", type=Path, default=Path("workloads"))
    bgen.add_argument(
        "--metadata", type=Path, default=Path("workloads/metadata/hw-910b_kp920.json"))
    bgen.add_argument("--kernels", type=Path, default=Path("kernels/frozen.lock.json"))

    run = sub.add_parser("run", help=SUBCOMMANDS["run"][0])
    run.add_argument("file", type=Path, help="被测方案 JSON")
    run.add_argument("--workload", default="moe-offload")
    run.add_argument("--root", type=Path, default=Path("workloads"))
    run.add_argument(
        "--metadata", type=Path, default=Path("workloads/metadata/hw-910b_kp920.json"))
    run.add_argument("--kernels", type=Path, default=Path("kernels/frozen.lock.json"))
    run.add_argument("--mock", action="store_true",
                     help="用 mock 解析式执行器（逐层 roofline；真机 adapter M1 提供）")
    run.add_argument("--host-sim", action="store_true",
                     help="用 host-sim 执行器（主机流程实测 + 逐 op 虚拟时钟，无 NPU 可跑）")
    run.add_argument("--overlap", action="store_true",
                     help="host-sim 专属：开启 provisional overlap（Q2 未裁决，默认关）")
    run.add_argument("--trace", action="store_true",
                     help="host-sim 专属：完整事件轨迹写 akb_trace_*.json")
    run.add_argument("-o", "--out-dir", type=Path, default=Path("reports"),
                     help="报告输出目录（默认 ./reports）")

    from akbench import cli_suite

    cli_suite.add_parsers(sub)
    return parser


def _cmd_doctor(args: argparse.Namespace) -> int:
    from akbench import doctor

    report = doctor.collect()
    if args.backfill is not None:
        if args.out is None:
            print("doctor error: --backfill 需要 --out", file=sys.stderr)
            return 1
        metadata = doctor.load_reference(args.backfill)
        updated, changes = doctor.backfill(report, metadata)
        schema_path = args.backfill.parent / "schema.json"
        if schema_path.exists():
            import jsonschema

            jsonschema.validate(updated, json.loads(schema_path.read_text(encoding="utf-8")))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(updated, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8")
        print(f"backfill    : {args.backfill} -> {args.out}（{len(changes)} 处变更）")
        for c in changes:
            print(f"  {c['field']:28s} {c['old']!r} -> {c['new']!r}")
        print(f"provenance  : {updated['provenance']}")
        return 0
    if args.reference is not None:
        reference = doctor.load_reference(args.reference)
        report["comparison"] = doctor.compare(report, reference)

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        cpu = report["cpu"]
        print(f"host arch   : {report['host_arch']}")
        print(f"cpu         : {cpu.get('model') or '?'} ({cpu.get('arch') or '?'}), "
              f"{cpu.get('total_cores') or '?'} cores, "
              f"NUMA x{cpu.get('numa_node_count') or '?'}")
        if report["devices"]:
            for d in report["devices"]:
                print(f"npu {d['id']}      : {d['name']} [{d['health']}]")
        else:
            print("npu         : (none visible)")
        print(f"cann        : {report['cann'] or '(not found)'}")
        for reason in report["degraded"]:
            print(f"degraded    : {reason}")
        if report["comparison"] is not None:
            comp = report["comparison"]
            print(f"comparison  : {comp['status']}")
            for diff in comp["differences"]:
                print(f"  drift     : {diff['field']}: expected {diff['expected']}, "
                      f"actual {diff['actual']}")

    comp = report.get("comparison")
    return 1 if comp and comp["status"] == "drift" else 0


def _cmd_workload(args: argparse.Namespace) -> int:
    from akbench import workload as workload_mod

    try:
        w = workload_mod.load_workload(args.name, root=args.root)
    except workload_mod.WorkloadError as exc:
        print(f"workload error: {exc}", file=sys.stderr)
        return 1
    summary = workload_mod.summarize(w)
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print(workload_mod.format_summary(summary))
        if args.workload_command == "validate":
            print("validate    : OK")
    return 0


def _cmd_plan(args: argparse.Namespace) -> int:
    from akbench import plan as plan_mod
    from akbench import workload as workload_mod

    try:
        workload = workload_mod.load_workload(args.workload, root=args.root)
        report = plan_mod.validate_file(
            args.file, workload, metadata_path=args.metadata, kernels_path=args.kernels)
    except (workload_mod.WorkloadError, OSError, json.JSONDecodeError) as exc:
        print(f"plan error: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(report.as_dict(), ensure_ascii=False, indent=2))
    else:
        print(plan_mod.format_report(report, args.file))
    return 0 if report.ok else 1


def _cmd_baseline(args: argparse.Namespace) -> int:
    from akbench import plan as plan_mod
    from akbench import workload as workload_mod
    from akbench.executor import pipeline
    from akbench.framework.planning import PlanBuildError

    try:
        workload = workload_mod.load_workload(args.workload, root=args.root)
        metadata = plan_mod.load_json(args.metadata)
        kernels = plan_mod.load_json(args.kernels)
        baseline_set = pipeline.baselines_for(workload)
        generated = baseline_set.generate(args.name, workload, metadata)
    except (workload_mod.WorkloadError, PlanBuildError, pipeline.PipelineError,
            OSError, json.JSONDecodeError) as exc:
        print(f"baseline error: {exc}", file=sys.stderr)
        return 1
    # T4.4：生成器输出必须过 I3 校验器，不过即生成器 bug，拒绝写出。
    report = plan_mod.validate_plan(generated, workload, metadata, kernels,
                                    rules=baseline_set.rules)
    if not report.ok:
        print(plan_mod.format_report(report))
        return 1
    text = json.dumps(generated, ensure_ascii=False, indent=1) + "\n"
    if args.output is None:
        print(text, end="")
        return 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text, encoding="utf-8")

    npu_weight = sum(node.weight_bytes for item in generated["placement"]
                     if item["device"] == "ascend_npu"
                     for node in [workload.dag.nodes[item["op_id"]]])
    cpu_ops = sum(1 for item in generated["placement"]
                  if item["device"] == "kunpeng_cpu")
    budget = (metadata.get("capacity") or {}).get("hbm_budget_gib")
    print(f"baseline    : {args.name}")
    print(f"workload    : {workload.name}")
    print(f"placement   : {len(generated['placement'])} ops"
          f"（kunpeng_cpu {cpu_ops} / ascend_npu {len(generated['placement']) - cpu_ops}）")
    print(f"npu weight  : {npu_weight / 1024**3:.2f} GiB / 预算 {budget} GiB")
    print(f"streams     : {len(generated['order']['streams'])}")
    print(f"output      : {args.output}")
    print("validate    : OK（R1–R5 通过）")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    from akbench import plan as plan_mod
    from akbench import report as report_mod
    from akbench import workload as workload_mod
    from akbench.executor import pipeline

    if args.mock and args.host_sim:
        print("akb run: --mock 与 --host-sim 互斥，只能选一个执行器", file=sys.stderr)
        return 1
    if args.overlap and not args.host_sim:
        print("akb run: --overlap 仅在 --host-sim 下可用", file=sys.stderr)
        return 1
    if args.trace and not args.host_sim:
        print("akb run: --trace 仅在 --host-sim 下可用", file=sys.stderr)
        return 1
    if not args.mock and not args.host_sim:
        print("akb run: 真实 adapter 未实现（M1 上靶）；当前支持 --mock / --host-sim",
              file=sys.stderr)
        return NOT_IMPLEMENTED_EXIT
    adapter = None
    if args.host_sim:
        from akbench.executor.host_sim import HostSimAdapter, HostSimParams

        trace_dir = args.out_dir if args.trace else None
        adapter = HostSimAdapter(
            HostSimParams(overlap_enabled=args.overlap), trace_dir=trace_dir)
    try:
        workload = workload_mod.load_workload(args.workload, root=args.root)
        metadata = plan_mod.load_json(args.metadata)
        kernels = plan_mod.load_json(args.kernels)
        result = pipeline.run_evaluation(args.file, workload, metadata, kernels,
                                         adapter=adapter,
                                         out_dir=args.out_dir,
                                         plan_label=str(args.file))
    except (workload_mod.WorkloadError, pipeline.PipelineError,
            json.JSONDecodeError, OSError) as exc:
        print(f"run error: {exc}", file=sys.stderr)
        return 1

    print(f"plan        : {args.file}")
    print(f"workload    : {workload.name}")
    print(f"verdict     : {'accepted' if result.ok else 'rejected'}")
    if result.decode_comparison is not None:
        print(report_mod.render_decode_comparison(result.decode_comparison))
    elif result.score:
        score = result.score
        print(f"median tok/s: {score['plan_median_tok_s']}"
              f"（best baseline {score['best_baseline']}"
              f" {score['baseline_medians'][score['best_baseline']]}）")
        print(f"R / SAP     : {score['revenue_ratio']} / {score['sap']}")
        print(f"PlanScore   : {score['plan_score']}"
              f"（δ_c={score['delta_c']}，D={score['delay_penalty']}，synthetic）")
    for stage, paths in result.reports.items():
        print(f"report {stage:11s}: {paths[0]}")
    return 0 if result.ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return NOT_IMPLEMENTED_EXIT
    if args.command == "doctor":
        return _cmd_doctor(args)
    if args.command == "workload":
        return _cmd_workload(args)
    if args.command == "plan":
        if getattr(args, "plan_command", None) != "validate":
            parser.parse_args(["plan", "--help"])
        return _cmd_plan(args)
    if args.command == "baseline":
        if getattr(args, "baseline_command", None) != "gen":
            parser.parse_args(["baseline", "--help"])
        return _cmd_baseline(args)
    if args.command == "run":
        return _cmd_run(args)
    from akbench import cli_suite

    nested = {"bench": "bench_command", "suite": "suite_command"}
    if args.command in nested and getattr(args, nested[args.command], None) is None:
        parser.parse_args([args.command, "--help"])
    handler = getattr(cli_suite, f"cmd_{args.command}", None)
    if handler is None:
        print(f"akb {args.command}: 未实现", file=sys.stderr)
        return NOT_IMPLEMENTED_EXIT
    return handler(args)


if __name__ == "__main__":
    sys.exit(main())
