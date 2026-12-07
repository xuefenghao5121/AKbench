"""agentic 类 benchmark：纯 CPU 任务（kind: agentic，Domain A）。

剥离模型推理，只测编排、检索与序列化。两种内置任务：

- toolchain：每个任务现场生成记录、做 JSON 往返、排序与分组聚合，模拟工具调用的参数编解码；
- rag：先建倒排索引（fork 后子进程以 copy-on-write 共享），再并行检索、打包上下文。

输出摘要只取决于 case 的 seed / 规模，与 workers 无关；workers 只影响墙钟。
计时在预热之后，用 fork 进程池，pool.map 保持任务顺序。
golden.json 保存每个 case 的摘要，`akb bench golden <id>` 生成，提交前人工复核。
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import random
import time
from pathlib import Path
from typing import Any

from akbench.framework.backends import Backend
from akbench.framework.machine import Machine
from akbench.framework.plugin import (
    BenchmarkError,
    BenchmarkPlugin,
    BenchmarkRun,
    CaseResult,
    Correctness,
)
from akbench.framework.spec import SpecError, read_yaml

GOLDEN_FORMAT = "akb-golden/0.1"
_TASKS = ("toolchain", "rag")

#: rag 索引放模块全局，fork 之后子进程共享同一份（copy-on-write），不随任务重复序列化。
_RAG: dict[str, Any] = {}


def _combine(digests: list[str]) -> str:
    blob = "".join(f"{i}:{d}\n" for i, d in enumerate(digests))
    return hashlib.sha256(blob.encode()).hexdigest()


def _toolchain_job(job: dict[str, int]) -> str:
    rng = random.Random(job["seed"])
    records = [
        {"id": i, "key": rng.randrange(10_000), "value": rng.randrange(1_000_000),
         "tag": rng.randrange(3)}
        for i in range(job["records"])
    ]
    parsed = json.loads(json.dumps(records, separators=(",", ":")))
    parsed.sort(key=lambda r: (r["tag"], r["key"], r["id"]))
    total = 0
    groups = [0, 0, 0]
    for rec in parsed:
        total = (total + rec["value"] * (rec["key"] + 1)) % 1_000_003
        groups[rec["tag"]] += rec["value"]
    out = {"total": total, "groups": groups, "n": len(parsed),
           "head": parsed[0]["id"] if parsed else -1}
    return hashlib.sha256(json.dumps(out, separators=(",", ":")).encode()).hexdigest()


def _build_rag(records: int, seed: int) -> None:
    rng = random.Random(seed)
    vocab = 256
    docs: list[list[int]] = []
    index: dict[int, list[tuple[int, int]]] = {}
    for doc_id in range(records):
        tokens = [rng.randrange(vocab) for _ in range(12 + rng.randrange(20))]
        docs.append(tokens)
        tf: dict[int, int] = {}
        for token in tokens:
            tf[token] = tf.get(token, 0) + 1
        for token, count in tf.items():
            index.setdefault(token, []).append((doc_id, count))
    _RAG["docs"] = docs
    _RAG["index"] = index
    _RAG["vocab"] = vocab


def _rag_job(job: dict[str, int]) -> str:
    rng = random.Random(job["qseed"])
    vocab = _RAG["vocab"]
    query = [rng.randrange(vocab) for _ in range(job["qlen"])]
    scores: dict[int, int] = {}
    index = _RAG["index"]
    for token in query:
        for doc_id, tf in index.get(token, ()):
            scores[doc_id] = scores.get(doc_id, 0) + tf
    top = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:job["k"]]
    docs = _RAG["docs"]
    packed = {"top": top, "context": [docs[doc_id] for doc_id, _ in top]}
    return hashlib.sha256(json.dumps(packed, separators=(",", ":")).encode()).hexdigest()


def _run_pool(workers: int, fn: Any, jobs: list[dict[str, int]], loops: int,
              repeats: int) -> tuple[list[float], str]:
    """预热一次后计时。返回 (每次重复的毫秒, 摘要)。摘要在各次重复之间必须相同。"""
    ctx = multiprocessing.get_context("fork")
    digests: list[str] = []
    samples: list[float] = []
    with ctx.Pool(workers) as pool:
        def once() -> str:
            return _combine(pool.map(fn, jobs, chunksize=1))

        once()
        for _ in range(repeats):
            t0 = time.perf_counter()
            for _ in range(loops):
                digests.append(once())
            samples.append((time.perf_counter() - t0) * 1e3)
    if any(d != digests[0] for d in digests):
        raise BenchmarkError("输出摘要随重复变化，任务不是确定性的")
    return samples, digests[0]


class AgenticBenchmark(BenchmarkPlugin):
    task: str
    knobs: dict[str, dict[str, Any]]
    presets: dict[str, dict[str, Any]]
    loops: int

    def load(self) -> None:
        raw = self.spec.raw
        where = str(self.spec.path)
        self.task = str(raw.get("task") or "")
        if self.task not in _TASKS:
            raise SpecError(f"{where}.task: 只能是 {_TASKS}（收到 {self.task!r}）")
        self.knobs = {}
        for name, block in (raw.get("knobs") or {}).items():
            block = block if isinstance(block, dict) else {"default": block}
            if "default" not in block:
                raise SpecError(f"{where}.knobs.{name}: 缺 default")
            self.knobs[str(name)] = block
        if "workers" not in self.knobs:
            raise SpecError(f"{where}.knobs.workers: agentic benchmark 必填")
        self.presets = {str(k): dict(v or {}) for k, v in (raw.get("presets") or {}).items()}
        for name, knobs in self.presets.items():
            unknown = set(knobs) - set(self.knobs)
            if unknown:
                raise SpecError(f"{where}.presets.{name}: 未知 knob {sorted(unknown)}")
        self.loops = int(raw.get("timing_loops") or 1)
        if self.loops < 1:
            raise SpecError(f"{where}.timing_loops: 必须 ≥ 1")
        if not raw.get("cases"):
            raise SpecError(f"{where}.cases: 至少一个 case")
        for case in raw["cases"]:
            for key in ("id", "tasks", "records", "seed"):
                if case.get(key) in (None, ""):
                    raise SpecError(f"{where}.cases: 每个 case 需要 {key}")

    # -- 契约 ----------------------------------------------------------------

    def default_config(self, machine: Machine) -> dict[str, Any]:
        return {"knobs": {}, "source": "defaults"}

    def named_config(self, name: str, machine: Machine) -> dict[str, Any]:
        if name not in self.presets:
            raise BenchmarkError(f"{self.spec.id} 没有名为 {name!r} 的预设；可选 "
                                 f"{sorted(self.presets)}")
        return {"knobs": dict(self.presets[name]), "source": f"preset:{name}"}

    def load_config(self, path: Path, machine: Machine) -> dict[str, Any]:
        path = Path(path)
        data = (json.loads(path.read_text(encoding="utf-8")) if path.suffix == ".json"
                else read_yaml(path))
        knobs = data.get("knobs", data) if isinstance(data, dict) else None
        if not isinstance(knobs, dict):
            raise BenchmarkError(f"{path}: agentic 配置应是 knob 取值表")
        return {"knobs": dict(knobs), "source": str(path)}

    def validate_config(self, config: dict[str, Any], machine: Machine) -> list[str]:
        errors = []
        given = config.get("knobs") or {}
        for name, value in given.items():
            if name not in self.knobs:
                errors.append(f"未知 knob {name!r}（可调：{', '.join(sorted(self.knobs))}）")
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                errors.append(f"knob {name} 必须是数字（收到 {value!r}）")
                continue
            errors.extend(self._range_errors(name, float(value)))
        return errors

    def _range_errors(self, name: str, value: float) -> list[str]:
        block = self.knobs[name]
        errors = []
        if "min" in block and value < float(block["min"]):
            errors.append(f"knob {name}={value:g} 小于下限 {block['min']}")
        if "max" in block and value > float(block["max"]):
            errors.append(f"knob {name}={value:g} 大于上限 {block['max']}")
        if block.get("integer") and value != int(value):
            errors.append(f"knob {name} 必须是整数（收到 {value:g}）")
        return errors

    def _workers(self, config: dict[str, Any]) -> int:
        given = config.get("knobs") or {}
        value = given.get("workers", self.knobs["workers"]["default"])
        return int(value)

    def _jobs(self, case: dict[str, Any]) -> list[dict[str, int]]:
        tasks = int(case["tasks"])
        if tasks < 1 or int(case["records"]) < 1:
            raise BenchmarkError(f"{case['id']}: tasks 与 records 必须 ≥ 1")
        if self.task == "toolchain":
            records = int(case["records"])
            base = int(case["seed"]) * 1_000_003
            return [{"seed": base + i, "records": records} for i in range(tasks)]
        base = int(case["seed"]) * 1_000_003
        k = int(case.get("k", 8))
        qlen = int(case.get("qlen", 8))
        return [{"qseed": base + i, "k": k, "qlen": qlen} for i in range(tasks)]

    def _prepare(self, case: dict[str, Any]) -> None:
        if self.task == "rag":
            _build_rag(int(case["records"]), int(case["seed"]))

    def digest(self, case: dict[str, Any], config: dict[str, Any]) -> str:
        """一个 case 的输出摘要。workers 不影响结果，固定单进程计算，避免为了摘要去 fork。"""
        del config
        self._prepare(case)
        fn = _toolchain_job if self.task == "toolchain" else _rag_job
        return _combine([fn(job) for job in self._jobs(case)])

    def write_golden(self, backend: Backend, machine: Machine) -> Path:
        self.require_backend(backend)
        config = self.default_config(machine)
        doc = {
            "format": GOLDEN_FORMAT,
            "benchmark": self.spec.id,
            "version": self.spec.version,
            "note": "输出摘要与 workers 无关。生成后请人工复核再提交。",
            "cases": {str(case["id"]): self.digest(case, config) for case in self.cases()},
        }
        path = self.spec.root / "golden.json"
        path.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        return path

    def _golden(self) -> dict[str, str] | None:
        path = self.spec.root / "golden.json"
        if not path.is_file():
            return None
        doc = json.loads(path.read_text(encoding="utf-8"))
        if doc.get("format") != GOLDEN_FORMAT or doc.get("benchmark") != self.spec.id:
            raise BenchmarkError(f"{path} 不是 {self.spec.id} 的 {GOLDEN_FORMAT} golden")
        return {str(k): str(v) for k, v in (doc.get("cases") or {}).items()}

    def run(self, backend: Backend, config: dict[str, Any], machine: Machine,
            repeats: int = 1, label: str = "base") -> BenchmarkRun:
        self.require_backend(backend)
        errors = self.validate_config(config, machine)
        if errors:
            return self._result(backend, label, config, [],
                                Correctness(False, "配置未过 knob 范围校验", errors), [])
        golden = self._golden()
        if golden is None:
            return self._result(backend, label, config, [], Correctness(
                False, "缺少 golden.json", ["先运行 akb bench golden，人工复核后提交"]), [])
        workers = self._workers(config)
        fn = _toolchain_job if self.task == "toolchain" else _rag_job
        cases: list[CaseResult] = []
        mismatches: list[str] = []
        for case in self.cases():
            self._prepare(case)
            samples, digest = _run_pool(workers, fn, self._jobs(case), self.loops, repeats)
            expected = golden.get(str(case["id"]))
            if expected != digest:
                mismatches.append(f"{case['id']}: 摘要 {digest[:12]} ≠ golden "
                                  f"{(expected or '缺失')[:12]}")
            cases.append(CaseResult(
                case_id=str(case["id"]), samples=samples,
                details={"digest": digest, "workers": workers, "loops": self.loops}))
        if mismatches:
            correctness = Correctness(False, "输出摘要与 golden.json 不一致", mismatches)
        else:
            correctness = Correctness(True, "每个 case 的输出摘要等于 golden.json")
        notes = ["墙钟含进程池调度与序列化，不含预热；摘要与 workers 无关"]
        return self._result(backend, label, config, cases, correctness, notes)

    def _result(self, backend, label, config, cases, correctness, notes):
        digest = hashlib.sha256(json.dumps({"knobs": config.get("knobs") or {},
                                            "loops": self.loops}, sort_keys=True).encode())
        return BenchmarkRun(
            benchmark_id=self.spec.id, version=self.spec.version, config_label=label,
            backend=backend.name, tier=backend.tier_for(self.spec.id),
            metric=self.spec.primary_metric, cases=cases, correctness=correctness,
            config={"source": config.get("source"), "knobs": config.get("knobs") or {},
                    "config_sha256": digest.hexdigest()},
            notes=notes)
