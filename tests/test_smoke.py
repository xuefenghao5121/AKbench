"""I0 冒烟测试：包可导入、版本号存在、CLI 占位行为符合验收标准。"""

import subprocess
import sys

import akbench
from akbench.cli import NOT_IMPLEMENTED_EXIT, SUBCOMMANDS, main


def test_version_exposed():
    assert akbench.__version__ == "0.2.0"


def test_unimplemented_subcommands_are_placeholder():
    # I5 落地 run --mock 后，占位子命令清零（真实 adapter 走 run 的 M1 分支）
    placeholders = [c for c, (_, iteration) in SUBCOMMANDS.items() if iteration is not None]
    assert placeholders == []
    for command in placeholders:
        assert main([command]) == NOT_IMPLEMENTED_EXIT


def test_no_subcommand_returns_placeholder_exit(capsys):
    assert main([]) == NOT_IMPLEMENTED_EXIT
    assert "akb" in capsys.readouterr().out


def test_python_m_dash_m_equivalence():
    proc = subprocess.run(
        [sys.executable, "-m", "akbench", "--version"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert akbench.__version__ in proc.stdout
