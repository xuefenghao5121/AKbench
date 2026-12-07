"""受限算术表达式求值（benchmark YAML 里的 bytes/flops/约束）。

只接受数字、变量名、四则/幂/整除/取模、比较、布尔与或非、三元表达式和白名单函数；
属性访问、下标、任意调用一律拒绝，保证 YAML 不能执行代码。
"""

from __future__ import annotations

import ast
import math
from collections.abc import Mapping
from typing import Any


class ExprError(ValueError):
    """表达式语法不受支持、引用未定义变量或求值失败。"""


def _step(x: float) -> float:
    return 1.0 if x > 0 else 0.0


FUNCTIONS = {
    "min": min,
    "max": max,
    "abs": abs,
    "ceil": math.ceil,
    "floor": math.floor,
    "log2": math.log2,
    "sqrt": math.sqrt,
    "step": _step,
}

_BINOPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.FloorDiv: lambda a, b: a // b,
    ast.Mod: lambda a, b: a % b,
    ast.Pow: lambda a, b: a ** b,
}
_CMPOPS = {
    ast.Lt: lambda a, b: a < b,
    ast.LtE: lambda a, b: a <= b,
    ast.Gt: lambda a, b: a > b,
    ast.GtE: lambda a, b: a >= b,
    ast.Eq: lambda a, b: a == b,
    ast.NotEq: lambda a, b: a != b,
}


def _eval(node: ast.AST, env: Mapping[str, Any], text: str) -> Any:
    if isinstance(node, ast.Expression):
        return _eval(node.body, env, text)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float, bool)):
        return node.value
    if isinstance(node, ast.Name):
        if node.id in env:
            return env[node.id]
        raise ExprError(f"表达式 {text!r} 引用未定义变量 {node.id!r}")
    if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
        left, right = _eval(node.left, env, text), _eval(node.right, env, text)
        try:
            return _BINOPS[type(node.op)](left, right)
        except ZeroDivisionError as exc:
            raise ExprError(f"表达式 {text!r} 除以 0") from exc
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd, ast.Not)):
        value = _eval(node.operand, env, text)
        if isinstance(node.op, ast.USub):
            return -value
        if isinstance(node.op, ast.Not):
            return not value
        return value
    if isinstance(node, ast.BoolOp):
        values = [_eval(v, env, text) for v in node.values]
        return all(values) if isinstance(node.op, ast.And) else any(values)
    if isinstance(node, ast.Compare) and all(type(op) in _CMPOPS for op in node.ops):
        left = _eval(node.left, env, text)
        for op, comparator in zip(node.ops, node.comparators):
            right = _eval(comparator, env, text)
            if not _CMPOPS[type(op)](left, right):
                return False
            left = right
        return True
    if isinstance(node, ast.IfExp):
        cond = _eval(node.test, env, text)
        return _eval(node.body if cond else node.orelse, env, text)
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id in FUNCTIONS and not node.keywords):
        args = [_eval(a, env, text) for a in node.args]
        try:
            return FUNCTIONS[node.func.id](*args)
        except (TypeError, ValueError) as exc:
            raise ExprError(f"表达式 {text!r} 调用 {node.func.id} 失败：{exc}") from exc
    raise ExprError(f"表达式 {text!r} 含不支持的语法 {type(node).__name__}")


def evaluate(text: Any, env: Mapping[str, Any]) -> Any:
    """求值一条表达式；数字原样返回，字符串按受限语法解析。"""
    if isinstance(text, bool):
        return text
    if isinstance(text, (int, float)):
        return text
    if not isinstance(text, str):
        raise ExprError(f"表达式必须是数字或字符串（收到 {text!r}）")
    try:
        tree = ast.parse(text.strip(), mode="eval")
    except SyntaxError as exc:
        raise ExprError(f"表达式 {text!r} 语法错误：{exc.msg}") from exc
    return _eval(tree, env, text)


def evaluate_number(text: Any, env: Mapping[str, Any]) -> float:
    value = evaluate(text, env)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ExprError(f"表达式 {text!r} 结果不是数字（{value!r}）")
    value = float(value)
    if not math.isfinite(value):
        raise ExprError(f"表达式 {text!r} 结果非有限值（{value}）")
    return value
