#!/usr/bin/env python3
"""假测量命令（akb-measure/0.1）：没有真机时演练 external-cmd 后端与校准流程。

stdin 收 bench 的测量请求，stdout 回 {"samples", "warmup", "correctness", "fingerprint"}。
"真机"用 host-sim 在 AKB_FAKE_TRUTH 机器（默认请求中的机器）上的结果乘 AKB_FAKE_SCALE，
再叠加确定性的相对噪声 AKB_FAKE_NOISE，模拟真机比仿真慢一个系数、且有采样抖动。
AKB_FAKE_BAD_CORRECTNESS=1 时回报输出校验失败。

真机测量命令的写法见 docs/reproduce.md §4；本脚本只用于测试与演示，结果永远不是实测。
"""

from __future__ import annotations

import hashlib
import json
import os
import sys

from akbench.framework.backends import SimBackend
from akbench.framework.machine import load_machine
from akbench.framework.registry import registry


def _noise(key: str, amplitude: float) -> float:
    h = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return 1.0 + amplitude * (2 * h - 1)


def main() -> int:
    req = json.load(sys.stdin)
    if req.get("protocol") != "akb-measure/0.1":
        print(f"unsupported protocol {req.get('protocol')!r}", file=sys.stderr)
        return 2
    machine = load_machine(os.environ.get("AKB_FAKE_TRUTH") or req["machine"])
    scale = float(os.environ.get("AKB_FAKE_SCALE", "1.3"))
    amplitude = float(os.environ.get("AKB_FAKE_NOISE", "0.01"))
    plugin = registry().plugin(req["benchmark"])
    config = {"plan": req["plan"]} if "plan" in req else req["config"]
    run = plugin.run(SimBackend(machine, "host-sim"), config, machine)
    case_id = str(req["case"]["id"])
    base = next(c.median for c in run.cases if c.case_id == case_id)
    tag = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]
    repeats = int(req.get("repeats") or 1)
    samples = [base * scale * _noise(f"{req['benchmark']}|{case_id}|{tag}|{i}", amplitude)
               for i in range(repeats)]
    ok = os.environ.get("AKB_FAKE_BAD_CORRECTNESS") != "1" and run.correctness.ok
    json.dump({
        "samples": [round(s, 6) for s in samples],
        "warmup": 1,
        "correctness": {"ok": ok, "basis": "fake_measure: host-sim 复算（非真机）"},
        "fingerprint": {"runtime": "fake_measure", "truth_machine": machine.id},
    }, sys.stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main())
