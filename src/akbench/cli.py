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
    "plan": ("调度方案校验（语法 + 语义）", "I3"),
    "baseline": ("静态基线方案生成（pd / af / pd_linear）", "I4"),
    "run": ("评测主流程：校验 -> 翻译 -> 执行 -> 采集 -> 报告", "I5"),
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

    workload = sub.add_parser("workload", help=SUBCOMMANDS["workload"][0])
    workload.add_argument("workload_command", choices=["show", "validate"], nargs="?",
                          default="show", help="show（默认）/ validate")
    workload.add_argument("name", nargs="?", default="moe-offload",
                          help="workload 名称或目录（默认 moe-offload）")
    workload.add_argument("--json", action="store_true", help="以 JSON 输出摘要")
    workload.add_argument("--root", type=Path, default=Path("workloads"),
                          help="workload 根目录（默认 ./workloads）")

    for name, (help_text, iteration) in SUBCOMMANDS.items():
        if name in ("doctor", "workload"):
            continue
        sub.add_parser(name, help=f"{help_text}（{iteration} 实现）")
    return parser


def _cmd_doctor(args: argparse.Namespace) -> int:
    from akbench import doctor

    report = doctor.collect()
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
    iteration = SUBCOMMANDS[args.command][1]
    print(f"akb {args.command}: 未实现（占位，{iteration} 落地）", file=sys.stderr)
    return NOT_IMPLEMENTED_EXIT


if __name__ == "__main__":
    sys.exit(main())
