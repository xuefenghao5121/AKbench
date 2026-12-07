"""S6：结果包审核从样本复算，篡改或无效运行都是 FAIL。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from akbench import cli
from akbench.framework.audit import audit


def _resign(package: Path) -> None:
    lines = []
    for path in sorted(p for p in package.rglob("*") if p.is_file() and p.name != "SHA256SUMS"):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        lines.append(f"{digest}  {path.relative_to(package)}")
    (package / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_audit_accepts_a_fresh_package(tmp_path: Path) -> None:
    assert cli.main(["suite", "run", "akb-train", "--backend", "host-sim",
                     "--no-fingerprint", "-o", str(tmp_path)]) == 0
    pkg = next(tmp_path.iterdir())
    report = audit(pkg / "result.json")
    assert report["status"] == "PASS", report["failures"]
    assert report["score_class"] == "estimate"
    assert cli.main(["audit", str(pkg / "result.json")]) == 0


def test_audit_rejects_tampered_samples(tmp_path: Path) -> None:
    assert cli.main(["suite", "run", "akb-train", "--backend", "host-sim",
                     "--no-fingerprint", "-o", str(tmp_path)]) == 0
    pkg = next(tmp_path.iterdir())
    result_path = pkg / "result.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    result["benchmarks"][0]["base"]["run"]["cases"][0]["samples"] = [1.0]
    result_path.write_text(json.dumps(result), encoding="utf-8")
    broken = audit(result_path)
    assert broken["status"] == "FAIL"
    assert any("sha256" in item for item in broken["failures"])

    _resign(pkg)
    tampered = audit(result_path)
    assert tampered["status"] == "FAIL"
    assert any("中位数" in item or "ratio" in item for item in tampered["failures"])


def test_audit_rejects_an_invalid_peak(tmp_path: Path) -> None:
    peak = tmp_path / "peak"
    peak.mkdir()
    (peak / "train-step-moe.yaml").write_text("grad_bucket_mb: 10000\n", encoding="utf-8")
    out = tmp_path / "out"
    assert cli.main(["suite", "run", "akb-train", "--backend", "host-sim",
                     "--peak-dir", str(peak), "--no-fingerprint", "-o", str(out)]) == 1
    pkg = next(out.iterdir())
    report = audit(pkg / "result.json")
    assert report["status"] == "FAIL"
    assert any("配置非法" in item for item in report["failures"])
