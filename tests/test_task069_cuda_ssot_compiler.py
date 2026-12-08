"""Unit tests for TASK-069/110 CUDA SSOT nvcc pin helpers (suite ensure_builds)."""

from __future__ import annotations

from pathlib import Path

import pytest

from run_task069_cuda_suite_compare import (
    _parse_export_assignment,
    cuda_compiler_matches_ssot,
    cuda_toolkit_paths_match_ssot,
    read_cached_cmake_bools,
    read_cached_cuda_compiler,
    read_cached_cudart_library,
    resolve_cuda_nvcc,
)


def test_parse_export_assignment() -> None:
    body = (
        "# comment\n"
        "export L2M_CUDA_TOOLKIT_VERSION=12.6\n"
        "export CUDA_HOME=/usr/local/cuda-12.6\n"
        'CUDACXX="/usr/local/cuda-12.6/bin/nvcc"\n'
    )
    assert _parse_export_assignment(body, "CUDA_HOME") == "/usr/local/cuda-12.6"
    assert _parse_export_assignment(body, "CUDACXX") == "/usr/local/cuda-12.6/bin/nvcc"
    assert _parse_export_assignment(body, "MISSING") == ""


def test_read_cached_cuda_compiler_filepath_and_string(tmp_path: Path) -> None:
    fp = tmp_path / "CMakeCache.txt"
    fp.write_text("CMAKE_CUDA_COMPILER:FILEPATH=/outside-a/nvcc\n", encoding="utf-8")
    assert read_cached_cuda_compiler(fp) == "/outside-a/nvcc"
    fp.write_text("CMAKE_CUDA_COMPILER:STRING=/outside-b/nvcc\n", encoding="utf-8")
    assert read_cached_cuda_compiler(fp) == "/outside-b/nvcc"
    assert read_cached_cuda_compiler(tmp_path / "missing") == ""


def test_resolve_cuda_nvcc_from_cudacxx(tmp_path: Path) -> None:
    nvcc = tmp_path / "nvcc"
    nvcc.write_text("#!/bin/sh\n", encoding="utf-8")
    nvcc.chmod(0o700)
    got = resolve_cuda_nvcc({"CUDACXX": str(nvcc)}, ssot_path=tmp_path / "absent.env")
    assert got == nvcc.resolve()


def test_resolve_cuda_nvcc_from_ssot_file(tmp_path: Path) -> None:
    toolkit = tmp_path / "cuda-12.6"
    bin_dir = toolkit / "bin"
    bin_dir.mkdir(parents=True)
    nvcc = bin_dir / "nvcc"
    nvcc.write_text("#!/bin/sh\n", encoding="utf-8")
    nvcc.chmod(0o700)
    ssot = tmp_path / "cuda-toolkit.env"
    ssot.write_text(
        f"export CUDA_HOME={toolkit}\nexport CUDACXX={nvcc}\n",
        encoding="utf-8",
    )
    got = resolve_cuda_nvcc({}, ssot_path=ssot)
    assert got == nvcc.resolve()


def test_resolve_cuda_nvcc_fail_closed_missing(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as exc:
        resolve_cuda_nvcc({}, ssot_path=tmp_path / "absent.env")
    assert exc.value.code == 2


def test_cuda_compiler_matches_ssot(tmp_path: Path) -> None:
    nvcc = tmp_path / "nvcc"
    nvcc.write_text("#!/bin/sh\n", encoding="utf-8")
    nvcc.chmod(0o700)
    want = nvcc.resolve()
    assert cuda_compiler_matches_ssot(str(nvcc), want) is True
    assert cuda_compiler_matches_ssot("/outside-a/missing-nvcc", want) is False
    assert cuda_compiler_matches_ssot("", want) is False


def test_toolkit_match_rejects_distro_cudart(tmp_path: Path) -> None:
    toolkit = tmp_path / "cuda-12.6"
    bin_dir = toolkit / "bin"
    lib_dir = toolkit / "lib64"
    bin_dir.mkdir(parents=True)
    lib_dir.mkdir(parents=True)
    nvcc = bin_dir / "nvcc"
    nvcc.write_text("#!/bin/sh\n", encoding="utf-8")
    nvcc.chmod(0o700)
    good_cudart = lib_dir / "libcudart.so"
    good_cudart.write_text("x", encoding="utf-8")
    cache = tmp_path / "CMakeCache.txt"
    cache.write_text(
        f"CMAKE_CUDA_COMPILER:STRING={nvcc}\n"
        f"CUDA_cudart_LIBRARY:FILEPATH={good_cudart}\n"
        "TASK066_DISABLE_FA_TILE:BOOL=ON\n",
        encoding="utf-8",
    )
    assert cuda_toolkit_paths_match_ssot(cache, nvcc.resolve()) is True
    assert read_cached_cmake_bools(cache, "TASK066_") == {
        "TASK066_DISABLE_FA_TILE": "ON"
    }
    assert read_cached_cudart_library(cache) == str(good_cudart)

    cache.write_text(
        f"CMAKE_CUDA_COMPILER:STRING={nvcc}\n"
        "CUDA_cudart_LIBRARY:FILEPATH=/outside-a/libcudart.so\n",
        encoding="utf-8",
    )
    assert cuda_toolkit_paths_match_ssot(cache, nvcc.resolve()) is False
