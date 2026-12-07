"""Generate-C++-Capture projects without a .sln, and the install whose activity exports them."""

import asyncio
from pathlib import Path

from nsight_graphics_mcp import cpp_capture


def _cmake_project(root: Path) -> Path:
    project = root / "CppCaptures" / "ngfx-replay__2026_12_06__11_09_09"
    project.mkdir(parents=True)
    (project / "ngfx-replay__2026_12_06__11_09_09.ngfx-cppcap").write_bytes(b"cppcap")
    (project / "CMakeLists.txt").write_text("project(Replay)", encoding="utf-8")
    (project / "CommandList00.cpp").write_text(
        """
        void play_frame() {
            pCommandList->SetPipelineState(g_PSO_1);
            pCommandList->DrawInstanced(3, 1, 0, 0);
        }
        """,
        encoding="utf-8",
    )
    return project


def test_find_project_by_cppcap_without_sln(tmp_path: Path) -> None:
    project = _cmake_project(tmp_path)
    assert cpp_capture.find_solution(tmp_path) is None
    assert cpp_capture.find_project(tmp_path) == project
    assert cpp_capture.find_project_file(tmp_path).suffix == ".ngfx-cppcap"


async def test_validation_accepts_a_cmake_project(tmp_path: Path) -> None:
    project = _cmake_project(tmp_path)
    validation = await cpp_capture.validate_cpp_capture_export(project, index_psos=False)
    assert validation["ok"]
    assert validation["solution"] is None
    assert validation["project_file"].endswith(".ngfx-cppcap")
    checks = {c["name"]: c for c in validation["checks"]}
    assert checks["project_file_exists"]["ok"]
    assert checks["solution_exists"]["severity"] == "warning"


async def test_wait_for_project_sees_a_cmake_project(tmp_path: Path) -> None:
    async def write_project_later() -> None:
        await asyncio.sleep(0.3)
        _cmake_project(tmp_path)

    writer = asyncio.create_task(write_project_later())
    result = await cpp_capture.wait_for_project(tmp_path, timeout_sec=10, poll_interval_sec=0.1, stable_for_sec=0.2)
    await writer
    assert result["ok"]
    assert result["project_file"].endswith(".ngfx-cppcap")
    assert result["solution"] is None


def test_classify_a_replay_that_never_enters_frame_debugger_mode() -> None:
    out = ("Preparing to enter frame debugger mode...\nCapturing frame 1...\nReplay completed successfully\n"
           "Preparing to enter frame debugger mode... Failed\nExiting...\n")
    verdict = cpp_capture.classify_generate_cpp_capture_output(stdout=out, returncode=1)
    assert verdict["status"] == "replay_never_entered_frame_debugger_mode"
    assert verdict["retryable"] is False


def test_classify_a_build_without_frame_trigger() -> None:
    out = "Please specify how to trigger the capture:\n- use '--wait-hotkey' ...\nInvalid activity options\n"
    verdict = cpp_capture.classify_generate_cpp_capture_output(stdout=out, returncode=1)
    assert verdict["status"] == "capture_trigger_not_supported"
    assert verdict["retryable"] is True


def test_activity_install_falls_back_from_2026_1_for_d3d12(tmp_path: Path) -> None:
    new = tmp_path / "Nsight Graphics 2026.1.0"
    old = tmp_path / "Nsight Graphics 2025.3.0"
    new.mkdir()
    old.mkdir()
    roots = [new, old]
    d3d = cpp_capture.cpp_capture_activity_install("D3D12", new, roots)
    assert Path(d3d["install_root"]) == old.resolve()
    vulkan = cpp_capture.cpp_capture_activity_install("Vulkan", new, roots)
    assert vulkan["install_root"] == str(new)
    keep = cpp_capture.cpp_capture_activity_install("D3D12", old, roots)
    assert keep["install_root"] == str(old)
    none = cpp_capture.cpp_capture_activity_install("D3D12", new, [new])
    assert none["install_root"] is None
