"""akb 命令行入口。

I0 阶段五个子命令全部为占位：解析成功后统一打印"未实现"并返回退出码 2。
后续迭代逐个替换为真实实现（I1 doctor / I2 workload / I3 plan / I4 baseline / I5 run）。
"""

import argparse
import sys

from akbench import __version__

#: 占位子命令的统一退出码（与 workplan I0 验收标准一致）
NOT_IMPLEMENTED_EXIT = 2

#: 子命令清单：名称 -> (帮助文本, 落地迭代)
SUBCOMMANDS: dict[str, tuple[str, str]] = {
    "doctor": ("环境自检：硬件指纹采集与比对", "I1"),
    "workload": ("workload 加载、校验与展示", "I2"),
    "plan": ("调度方案校验（语法 + 语义）", "I3"),
    "baseline": ("静态基线方案生成（pd / af / pd_linear）", "I4"),
    "run": ("评测主流程：校验 -> 翻译 -> 执行 -> 采集 -> 报告", "I5"),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="akb", description="a+k-bench 命令行工具")
    parser.add_argument("--version", action="version", version=f"akbench {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="<command>")
    for name, (help_text, iteration) in SUBCOMMANDS.items():
        sub.add_parser(name, help=f"{help_text}（{iteration} 实现）")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return NOT_IMPLEMENTED_EXIT
    iteration = SUBCOMMANDS[args.command][1]
    print(f"akb {args.command}: 未实现（占位，{iteration} 落地）", file=sys.stderr)
    return NOT_IMPLEMENTED_EXIT


if __name__ == "__main__":
    sys.exit(main())
