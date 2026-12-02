"""I1 采集器单测：双架构 fixture（workplan 全局规则 8）+ degraded 场景 + 比对。

fixture 来源见 tests/fixtures/README.md：
x86 为本机实测（中/英 locale 各一），鲲鹏 aarch64 与 npu-smi 为 constructed，
T1.6 上靶后以实测输出替换。
"""

import json
from pathlib import Path

import pytest

from akbench import doctor
from akbench.cli import main

FIX = Path(__file__).parent / "fixtures"


def fixture(name: str) -> str:
    return (FIX / name).read_text(encoding="utf-8")


# ----------------------------------------------------------- lscpu 解析（双架构）


def test_parse_lscpu_x86_zh_locale():
    fp = doctor.parse_lscpu(fixture("lscpu_x86_64_zh.txt"))
    assert fp["arch"] == "x86_64"
    assert fp["model"] == "13th Gen Intel(R) Core(TM) i7-13700"
    assert fp["total_cores"] == 24
    assert fp["sockets"] == 1
    assert fp["cores_per_socket"] == 16
    assert fp["threads_per_core"] == 2
    assert fp["numa_node_count"] == 1
    assert fp["numa_cpu_ranges"] == {"node0": "0-23"}


def test_parse_lscpu_x86_en_locale_same_values():
    """中英文 locale 必须解析出相同指纹（locale 双轨）。"""
    zh = doctor.parse_lscpu(fixture("lscpu_x86_64_zh.txt"))
    en = doctor.parse_lscpu(fixture("lscpu_x86_64_en.txt"))
    assert zh == en


def test_parse_lscpu_kunpeng_aarch64():
    """鲲鹏 constructed fixture：aarch64 走同一解析路径（架构双轨）。"""
    fp = doctor.parse_lscpu(fixture("lscpu_kunpeng920_aarch64_en.txt"))
    assert fp["arch"] == "aarch64"
    assert fp["model"] == "Kunpeng-920"
    assert fp["total_cores"] == 128
    assert fp["sockets"] == 2
    assert fp["cores_per_socket"] == 64
    assert fp["threads_per_core"] == 1
    assert fp["numa_node_count"] == 8
    assert len(fp["numa_cpu_ranges"]) == 8
    assert fp["numa_cpu_ranges"]["node7"] == "112-127"


def test_parse_lscpu_empty():
    assert doctor.parse_lscpu("")["arch"] is None


# -------------------------------------------------------------- npu-smi 解析


def test_parse_npu_smi_single_device():
    out = doctor.parse_npu_smi(fixture("npu_smi_910b_single.txt"))
    assert out["tool_version"] == "24.1.0"
    assert out["driver_version"] == "24.1.0"
    assert len(out["devices"]) == 1
    d = out["devices"][0]
    assert d["id"] == 0
    assert d["name"] == "910B3"
    assert d["health"] == "OK"
    assert d["bus_id"] == "0000:C1:00.0"
    assert d["memory_used_mb"] == 423
    assert d["memory_total_mb"] == 32768


def test_parse_npu_smi_multi_device_with_alarm():
    out = doctor.parse_npu_smi(fixture("npu_smi_910b_x8.txt"))
    assert len(out["devices"]) == 8
    alarm = [d for d in out["devices"] if d["health"] != "OK"]
    assert len(alarm) == 1
    assert alarm[0]["id"] == 5
    assert alarm[0]["health"] == "Alarm"


def test_parse_npu_smi_garbage_raises():
    with pytest.raises(ValueError):
        doctor.parse_npu_smi("not an npu-smi output at all")


# ---------------------------------------------------------------- collect 与 degraded


def make_runner(outputs: dict, errors: dict):
    def runner(cmd: list[str]) -> str:
        key = tuple(cmd)
        if key in errors:
            raise errors[key]
        return outputs[key]

    return runner


LSCPU_X86 = ("lscpu",)


def test_collect_missing_npusmi_degraded():
    runner = make_runner(
        {LSCPU_X86: fixture("lscpu_x86_64_en.txt")},
        {("npu-smi", "info"): FileNotFoundError("npu-smi")},
    )
    report = doctor.collect(runner=runner)
    assert report["devices"] == []
    assert "npu-smi unavailable" in report["degraded"]
    assert "CANN toolkit not found" in report["degraded"]
    assert report["cpu"]["arch"] == "x86_64"


def test_collect_npusmi_execution_failed():
    runner = make_runner(
        {LSCPU_X86: fixture("lscpu_x86_64_en.txt")},
        {("npu-smi", "info"): RuntimeError("npu-smi exited with 1: ...")},
    )
    report = doctor.collect(runner=runner)
    assert "npu-smi execution failed" in report["degraded"]


def test_collect_npusmi_unparseable():
    runner = make_runner(
        {LSCPU_X86: fixture("lscpu_x86_64_en.txt"), ("npu-smi", "info"): "garbage"},
        {},
    )
    report = doctor.collect(runner=runner)
    assert "npu-smi output unparseable" in report["degraded"]


def test_collect_arm_host_full_npu():
    """鲲鹏目标机形态：aarch64 + 单卡 910B，无 degraded 项。"""
    runner = make_runner(
        {
            LSCPU_X86: fixture("lscpu_kunpeng920_aarch64_en.txt"),
            ("npu-smi", "info"): fixture("npu_smi_910b_single.txt"),
        },
        {},
    )
    report = doctor.collect(runner=runner)
    # host_arch 是采集进程所在机器；本机为 x86_64，与 fixture 的 aarch64 不同，
    # 因此这里只验证 CPU/NPU 解析本身，arch 交叉检查由下一测试覆盖
    assert report["cpu"]["arch"] == "aarch64"
    assert len(report["devices"]) == 1


def test_collect_arch_mismatch_flagged(monkeypatch):
    monkeypatch.setattr(doctor.platform, "machine", lambda: "aarch64")
    runner = make_runner(
        {
            LSCPU_X86: fixture("lscpu_x86_64_en.txt"),
            ("npu-smi", "info"): fixture("npu_smi_910b_single.txt"),
        },
        {},
    )
    report = doctor.collect(runner=runner)
    assert any("lscpu arch (x86_64) != host arch (aarch64)" in r for r in report["degraded"])


# --------------------------------------------------------------------- 比对


def test_compare_match_and_drift():
    actual = {
        "cpu": {"arch": "aarch64", "model": "Kunpeng-920", "total_cores": 128,
                "numa_node_count": 8},
        "devices": [{"id": 0, "name": "910B3", "health": "OK"}],
        "cann": "8.0.RC1",
    }
    reference = {
        "cpu": {"arch": "aarch64", "model": "Kunpeng-920", "total_cores": 128,
                "numa_node_count": 8},
        "npu": {"count": 1, "model": "910B3"},
        "software": {"cann_version": "8.0.RC1"},
    }
    assert doctor.compare(actual, reference)["status"] == "match"

    reference["cpu"]["total_cores"] = 64
    reference["npu"]["count"] = 8
    comp = doctor.compare(actual, reference)
    assert comp["status"] == "drift"
    fields = {d["field"] for d in comp["differences"]}
    assert fields == {"cpu.total_cores", "npu.count"}


def test_metadata_file_passes_schema():
    reference = doctor.load_reference(
        Path("workloads/metadata/hw-910b_kp920.json")
    )
    assert reference["cpu"]["arch"] == "aarch64"


# --------------------------------------------------------------------- CLI


def test_cli_doctor_json_on_this_machine(capsys):
    """本机真实采集：无 NPU -> devices 为空 + degraded 含 npu-smi unavailable（I1 验收）。"""
    code = main(["doctor", "--json"])
    out = json.loads(capsys.readouterr().out)
    assert code == 0
    assert out["devices"] == []
    assert "npu-smi unavailable" in out["degraded"]
    assert out["cpu"]["arch"] == "x86_64"


def test_cli_doctor_reference_drift_exit_code(capsys, tmp_path):
    ref = json.loads(Path("workloads/metadata/hw-910b_kp920.json").read_text(encoding="utf-8"))
    ref_file = tmp_path / "ref.json"
    ref_file.write_text(json.dumps(ref), encoding="utf-8")
    code = main(["doctor", "--json", "--reference", str(ref_file)])
    out = json.loads(capsys.readouterr().out)
    assert code == 1
    assert out["comparison"]["status"] == "drift"
    assert {d["field"] for d in out["comparison"]["differences"]} >= {"cpu.arch"}
