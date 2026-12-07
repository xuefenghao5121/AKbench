"""仓库内数据目录定位：AKB_ROOT 环境变量优先，否则取源码树根目录。"""

from __future__ import annotations

import os
from pathlib import Path

SOURCE_ROOT = Path(__file__).resolve().parents[2]


def repo_root() -> Path:
    env = os.environ.get("AKB_ROOT")
    return Path(env).resolve() if env else SOURCE_ROOT


def relative(path: str | Path) -> str:
    """仓库内路径写成相对仓库根，便于结果包跨机器比较；仓库外原样返回。"""
    try:
        return str(Path(path).resolve().relative_to(repo_root()))
    except ValueError:
        return str(path)


def resolve(ref: str | Path, base_dir: Path | None = None) -> Path:
    """'./x' 或 '../x' 相对 base_dir；绝对路径原样；其余相对仓库根。"""
    text = str(ref)
    path = Path(text)
    if path.is_absolute():
        return path
    if base_dir is not None and (text.startswith("./") or text.startswith("../")):
        return (base_dir / path).resolve()
    return (repo_root() / path).resolve()
