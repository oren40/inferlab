"""Tests for best-effort system provenance in benchmark artifacts."""
from __future__ import annotations

from inferlab import harness, sysinfo


def test_parse_gpu_query_keeps_identity_and_trained_pcie_link():
    text = (
        "0, NVIDIA GeForce RTX 5090, GPU-1234abcd, 580.88, 95.02.18.80.01, 32607, "
        "5, 16, 5, 16\n"
    )
    devices = sysinfo.parse_gpu_query(text)
    assert len(devices) == 1
    device = devices[0]
    assert device["index"] == 0
    assert device["name"] == "NVIDIA GeForce RTX 5090"
    assert device["uuid"] == "GPU-1234abcd"
    assert device["driver"] == "580.88"
    assert device["vbios"] == "95.02.18.80.01"
    assert device["memory_mib"] == 32607
    assert device["pcie"] == {
        "gen_current": 5,
        "width_current": 16,
        "gen_max": 5,
        "width_max": 16,
    }


def test_parse_core_gpu_query_marks_unreported_fields_unknown():
    devices = sysinfo.parse_gpu_query(
        "1, NVIDIA GeForce RTX 5090, GPU-abcd, 580.88, 32607\n",
        sysinfo.GPU_CORE_FIELDS,
    )
    assert devices[0]["index"] == 1
    assert devices[0]["memory_mib"] == 32607
    assert devices[0]["pcie"] == {
        "gen_current": None,
        "width_current": None,
        "gen_max": None,
        "width_max": None,
    }


def test_parse_driver_cuda_and_nvcc_versions():
    header = (
        "| NVIDIA-SMI 580.88                 Driver Version: 580.88         "
        "CUDA Version: 13.0     |\n"
    )
    assert sysinfo.parse_cuda_version(header) == "13.0"
    nvcc = (
        "nvcc: NVIDIA (R) Cuda compiler driver\n"
        "Cuda compilation tools, release 12.8, V12.8.61\n"
        "Build cuda_12.8.r12.8/compiler.35404607_0\n"
    )
    assert sysinfo.parse_nvcc_version(nvcc) == "12.8"
    assert sysinfo.parse_cuda_version("no header") is None
    assert sysinfo.parse_nvcc_version("no compiler") is None


def test_collect_without_nvidia_smi_degrades_instead_of_failing(monkeypatch):
    monkeypatch.setattr(sysinfo, "_run", lambda *args, **kwargs: None)
    payload = sysinfo.collect()
    assert payload["gpu"]["available"] is False
    assert payload["gpu"]["devices"] == []
    assert payload["gpu"]["error"]
    assert payload["host"]["os"]
    assert payload["host"]["python"]


def test_bench_artifact_records_system_and_operator_provenance():
    cfg = harness.BenchConfig(
        url="http://localhost:8000",
        model="m",
        backend_label="rtx5090-vllm-nvfp4",
        engine="vllm",
        engine_version="vLLM 0.11.2",
        operator_notes=["weights on NVMe, cold page cache", "DDR5-5600"],
        gpu_index=0,
    )
    result = harness.BenchResult(
        config=cfg,
        samples=[],
        vram={"enabled": False},
        wall_time_s=1.0,
        system={
            "host": {
                "os": "Linux",
                "os_release": "6.8.0",
                "cpu": "AMD Ryzen 9 7950X",
                "ram_gib": 64.0,
            },
            "gpu": {
                "available": True,
                "devices": [
                    {
                        "name": "NVIDIA GeForce RTX 5090",
                        "driver": "580.88",
                        "memory_mib": 32607,
                        "pcie": {"gen_current": 5, "width_current": 16},
                    }
                ],
            },
        },
    )
    payload = result.to_dict()
    assert payload["config"]["engine_version"] == "vLLM 0.11.2"
    assert payload["config"]["operator_notes"] == [
        "weights on NVMe, cold page cache",
        "DDR5-5600",
    ]
    assert payload["config"]["gpu_index"] == 0
    assert payload["system"]["gpu"]["devices"][0]["pcie"]["width_current"] == 16

    lines = harness.system_summary(result)
    assert "NVIDIA GeForce RTX 5090" in lines[0]
    assert "PCIe 5.0 x16" in lines[0]
    assert "AMD Ryzen 9 7950X" in lines[1]
    assert "64.0 GiB RAM" in lines[1]


def test_report_renders_engine_build_and_system_provenance():
    from inferlab import report

    result = {
        "schema": "inferlab.bench/1",
        "timestamp": 0.0,
        "harness_commit": "abc12345",
        "config": {
            "url": "http://localhost:8000",
            "model": "m",
            "backend_label": "rtx5090-vllm-nvfp4",
            "engine": "vllm",
            "engine_version": "vLLM 0.11.2",
            "operator_notes": ["weights on NVMe, cold page cache", "DDR5-5600"],
            "workloads": ["chat-short"],
            "workload_specs": [{"name": "chat-short", "sha256": "x", "max_tokens": 128}],
            "concurrencies": [1],
            "max_tokens_override": None,
            "temperature": 0.0,
            "runs": 3,
            "warmup": 1,
            "sample_vram": True,
            "gpu_index": 0,
        },
        "system": {
            "host": {
                "os": "Linux",
                "os_release": "6.8.0",
                "cpu": "AMD Ryzen 9 7950X",
                "ram_gib": 64.0,
            },
            "gpu": {
                "available": True,
                "devices": [
                    {
                        "name": "NVIDIA GeForce RTX 5090",
                        "driver": "580.88",
                        "memory_mib": 32607,
                        "pcie": {"gen_current": 5, "width_current": 16},
                    }
                ],
            },
        },
        "vram": {"peak_mb": 24576.0, "samples": 10},
        "samples": [
            {
                "workload": "chat-short",
                "concurrency": 1,
                "prompt_tokens": 10,
                "completion_tokens": 100,
                "token_source": "usage",
                "ttft_ms": 120.0,
                "total_ms": 2200.0,
                "decode_tps": 48.0,
                "e2e_tps": 45.0,
                "error": None,
            }
        ],
    }
    md = report.render([result])
    assert "vLLM 0.11.2" in md
    assert "NVIDIA GeForce RTX 5090" in md
    assert "580.88" in md
    assert "5.0 x16" in md
    assert "Linux 6.8.0" in md
    assert "AMD Ryzen 9 7950X" in md
    assert "64.0 GiB" in md
    assert "weights on NVMe, cold page cache; DDR5-5600" in md


def test_report_provenance_says_unknown_instead_of_guessing():
    from inferlab import report

    result = {
        "schema": "inferlab.bench/1",
        "config": {"backend_label": "cpu-x", "engine": "llama.cpp", "model": "m"},
        "vram": {"enabled": False},
        "samples": [
            {
                "workload": "chat-short",
                "concurrency": 1,
                "prompt_tokens": 10,
                "completion_tokens": 100,
                "token_source": "usage",
                "ttft_ms": 120.0,
                "total_ms": 2200.0,
                "decode_tps": 48.0,
                "e2e_tps": 45.0,
                "error": None,
            }
        ],
    }
    md = report.render([result])
    assert "No measured row yet" not in md
    assert "| cpu-x | - | - | - | - | - | - | - |" in md


def test_synthetic_system_block_is_not_hardware_evidence():
    cfg = harness.BenchConfig(url="http://x", model="m")
    result = harness.BenchResult(
        config=cfg,
        samples=[],
        vram={"enabled": False},
        wall_time_s=1.0,
        system={"synthetic": True, "note": "pipeline test; system info not captured"},
    )
    assert harness.system_summary(result) == []
    assert result.to_dict()["system"]["synthetic"] is True
