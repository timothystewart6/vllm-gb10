#!/usr/bin/env python3
"""Tests for check-updates.sh using deterministic mocked upstream APIs."""

import importlib.util
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path


SOURCE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SOURCE_ROOT / "scripts"))
MONITOR_POLICY_SPEC = importlib.util.spec_from_file_location(
    "validate_monitor_update",
    SOURCE_ROOT / "scripts" / "validate-monitor-update.py",
)
MONITOR_POLICY = importlib.util.module_from_spec(MONITOR_POLICY_SPEC)
assert MONITOR_POLICY_SPEC.loader is not None
MONITOR_POLICY_SPEC.loader.exec_module(MONITOR_POLICY)
VERSIONS_DIFF_SPEC = importlib.util.spec_from_file_location(
    "versions_diff",
    SOURCE_ROOT / "scripts" / "versions_diff.py",
)
VERSIONS_DIFF = importlib.util.module_from_spec(VERSIONS_DIFF_SPEC)
assert VERSIONS_DIFF_SPEC.loader is not None
VERSIONS_DIFF_SPEC.loader.exec_module(VERSIONS_DIFF)

MONITOR_FIXTURE_BASELINE = {
    "B12X_VERSION": "1.5.0",
    "CUDA_BASE_DIGEST": (
        "sha256:a5b6256e470196fc1d5f8f62139d57d3662867746dfe1cb"
        "352d7652024047020"
    ),
    "FLASHINFER_REF": "v0.6.14",
    "INSTANTTENSOR_VERSION": "0.1.9",
    "NCCL_REF": "v2.30.7-1",
    "NUMBA_VERSION": "0.65.0",
    "QUACK_KERNELS_VERSION": "0.6.1",
    "TILELANG_VERSION": "0.1.9",
    "TORCHAUDIO_VERSION": "2.11.0",
    "TORCHVISION_VERSION": "0.26.0",
    "TORCH_VERSION": "2.11.0",
    "TRITON_VERSION": "3.6.0",
    "TRANSFORMERS_VERSION": "5.8.1",
    "TVM_FFI_VERSION": "0.1.10",
    "UV_VERSION": "0.11.32",
    "VLLM_REF": "v0.26.0",
}

MONITOR_FIXTURE_REQUIREMENTS = """torch==2.11.0
torchvision==0.26.0
torchaudio==2.11.0
apache-tvm-ffi==0.1.10
tilelang==0.1.9
numba==0.65.0
flashinfer-python==0.6.14
instanttensor>=0.1.9
quack-kernels==0.6.1"""

FAKE_CURL = r'''#!/usr/bin/env python3
import json
import os
import sys

url = sys.argv[-1]
if os.environ.get("FAKE_FAIL_ALL") == "1":
    sys.exit(22)
if "raw.githubusercontent.com" in url:
    if os.environ.get("FAKE_FAIL_RAW") == "1":
        sys.exit(22)
    missing_helper = os.environ.get("FAKE_MISSING_VLLM_HELPER")
    if missing_helper and url.endswith(f"/{missing_helper}"):
        sys.exit(22)
    empty_helper = os.environ.get("FAKE_EMPTY_VLLM_HELPER")
    if empty_helper and url.endswith(f"/{empty_helper}"):
        sys.exit(0)
    if url.endswith("/setup.py"):
        print(os.environ.get(
            "FAKE_B12X_SETUP",
            "setup(name='vllm', extras_require={'b12x': ['b12x==1.3.0']})",
        ))
    elif "/requirements/common.txt" in url:
        print(os.environ.get("FAKE_COMMON_REQUIREMENTS", "transformers>=4.45.0"))
    elif os.environ.get("FAKE_REQUIREMENTS") and "/requirements/build/" not in url:
        print(os.environ["FAKE_REQUIREMENTS"])
    elif "/v0.26.0/" in url and os.environ.get("FAKE_CURRENT_REQUIREMENTS") != "1":
        print("""torch==9.9.0
torchvision==9.8.0
torchaudio==9.7.0
apache-tvm-ffi==9.6.0
tilelang==9.5.0
numba==9.4.0
flashinfer-python==9.3.0.post2
quack-kernels==9.3.0""")
    else:
        print("""torch==2.11.0
torchvision==0.26.0
torchaudio==2.11.0
apache-tvm-ffi==0.1.10
tilelang==0.1.9
numba==0.65.0
flashinfer-python==0.6.14
quack-kernels==0.6.1""")
elif "vllm-project/vllm/releases/latest" in url:
    release = {"tag_name": os.environ.get("FAKE_VLLM_TAG", "v0.26.0")}
    if "FAKE_VLLM_RELEASE_NAME" in os.environ:
        release["name"] = os.environ["FAKE_VLLM_RELEASE_NAME"]
    if os.environ.get("FAKE_VLLM_RELEASE_PRERELEASE") == "1":
        release["prerelease"] = True
    print(json.dumps(release))
elif "NVIDIA/nccl/releases/latest" in url:
    print(json.dumps({"tag_name": os.environ.get("FAKE_NCCL_TAG", "v2.30.7-1")}))
elif "astral-sh/uv/releases/latest" in url:
    print(json.dumps({"tag_name": os.environ.get("FAKE_UV_TAG", "0.11.32")}))
elif "flashinfer-ai/flashinfer/releases/latest" in url:
    print(json.dumps({"tag_name": "v0.6.13"}))
elif "/whl/" in url and url.endswith("/torch/"):
    if os.environ.get("FAKE_TORCH_INDEX_HTML"):
        print(os.environ["FAKE_TORCH_INDEX_HTML"])
    else:
        print("""<a href="torch-9.9.0%2Bcu130-cp312-cp312-manylinux_2_28_x86_64.whl" data-core-metadata="sha256:x">x86</a>
<a href="torch-9.9.0%2Bcu130-cp312-cp312-manylinux_2_28_aarch64.whl" data-core-metadata="sha256:a">arm64</a>
<a href="torch-2.11.0%2Bcu130-cp312-cp312-manylinux_2_28_aarch64.whl" data-core-metadata="sha256:b">current</a>""")
elif url.endswith("aarch64.whl.metadata"):
    if os.environ.get("FAKE_FAIL_TORCH_METADATA") == "1":
        sys.exit(22)
    triton_version = "9.6.0" if "torch-9.9.0" in url else "3.6.0"
    metadata = os.environ.get("FAKE_TORCH_METADATA")
    if metadata is None:
        requirement = os.environ.get(
            "FAKE_TRITON_REQUIREMENT",
            f'triton=={triton_version}; platform_system == "Linux" and python_version < "3.15"',
        )
        metadata = f"Requires-Dist: {requirement}"
    print(metadata)
elif "/pypi/triton/json" in url:
    latest = os.environ.get("FAKE_TRITON_LATEST", "3.6.0")
    releases = os.environ.get("FAKE_TRITON_RELEASES", "3.6.0")
    print(json.dumps({
        "info": {"version": latest},
        "releases": {version: [{"filename": f"triton-{version}.whl"}]
                     for version in releases.split(",")},
    }))
elif "/pypi/nvidia-nvshmem-cu13/json" in url:
    print(json.dumps({"info": {"version": "3.4.5"}}))
elif "/pypi/transformers/json" in url:
    latest = os.environ.get("FAKE_TRANSFORMERS_VERSION", "5.8.1")
    releases = os.environ.get("FAKE_TRANSFORMERS_RELEASES", f"5.8.1,{latest}")
    print(json.dumps({
        "info": {"version": latest},
        "releases": {version: [{"filename": f"transformers-{version}.whl"}]
                     for version in releases.split(",")},
    }))
elif "/pypi/instanttensor/json" in url:
    latest = os.environ.get("FAKE_INSTANTTENSOR_VERSION", "0.1.9")
    releases = os.environ.get("FAKE_INSTANTTENSOR_RELEASES", f"0.1.9,{latest}")
    print(json.dumps({
        "info": {"version": latest},
        "releases": {version: [{"filename": f"instanttensor-{version}.whl"}]
                     for version in releases.split(",")},
    }))
elif "/pypi/" in url:
    print(json.dumps({"info": {"version": "0.0.0"}}))
elif "hub.docker.com" in url:
    print(json.dumps({"images": [{
        "architecture": "arm64",
        "digest": "sha256:a5b6256e470196fc1d5f8f62139d57d3662867746dfe1cb352d7652024047020"
    }]}))
else:
    print(f"unexpected URL: {url}", file=sys.stderr)
    sys.exit(22)
'''


def write_monitor_fixture_baseline(path):
    text = path.read_text(encoding="utf-8")
    current_values = parse_env(path)
    assert set(MONITOR_FIXTURE_BASELINE) == MONITOR_POLICY.ALLOWED_UPDATE_KEYS
    for key, value in MONITOR_FIXTURE_BASELINE.items():
        current = f"{key}={current_values[key]}"
        assert current in text
        text = text.replace(current, f"{key}={value}", 1)
    path.write_text(text, encoding="utf-8")


def set_apt_snapshot_age(path, days):
    """Control snapshot age in the temporary fixture, not the real apt lock."""
    snapshot = datetime.now(timezone.utc) - timedelta(days=days)
    stamp = snapshot.strftime("%Y%m%dT000000Z")
    display = snapshot.strftime("%Y-%m-%dT00:00:00Z")
    text = path.read_text(encoding="utf-8")
    timestamp = re.search(r"\d{8}T000000Z", text)
    display_timestamp = re.search(r"\d{4}-\d{2}-\d{2}T00:00:00Z", text)
    assert timestamp, "apt sources must contain a snapshot timestamp"
    assert display_timestamp, "apt sources must contain a display timestamp"
    text = text.replace(timestamp.group(), stamp)
    text = text.replace(display_timestamp.group(), display)
    path.write_text(text, encoding="utf-8")


def setup_case(directory, source_versions=None):
    root = Path(directory) / "repo"
    (root / "scripts").mkdir(parents=True)
    (root / "locks").mkdir()
    shutil.copy2(SOURCE_ROOT / "scripts" / "check-updates.sh", root / "scripts")
    shutil.copy2(
        SOURCE_ROOT / "scripts" / "validate-vllm-source-layout.sh",
        root / "scripts",
    )
    shutil.copy2(
        SOURCE_ROOT / "scripts" / "validate-monitor-update.py",
        root / "scripts",
    )
    shutil.copy2(
        SOURCE_ROOT / "scripts" / "update-versions-env.py",
        root / "scripts",
    )
    shutil.copy2(SOURCE_ROOT / "scripts" / "versions_env.py", root / "scripts")
    shutil.copy2(
        SOURCE_ROOT / "scripts" / "vllm_optional_extras.py", root / "scripts"
    )
    compatibility = root / "scripts" / "b12x_compatibility.py"
    shutil.copy2(SOURCE_ROOT / "scripts" / "b12x_compatibility.py", compatibility)
    compatibility.write_text(
        compatibility.read_text(encoding="utf-8").replace(
            'OVERRIDES = {',
            'OVERRIDES = {\n    "v0.26.0": ("1.3.0", "1.5.0"),\n'
            '    "v0.27.0rc1": ("1.3.0", "1.5.0"),\n',
            1,
        ),
        encoding="utf-8",
    )
    versions = root / "versions.env"
    if source_versions is None:
        shutil.copy2(SOURCE_ROOT / "versions.env", versions)
    else:
        versions.write_text(source_versions, encoding="utf-8")
    write_monitor_fixture_baseline(versions)
    shutil.copy2(
        SOURCE_ROOT / "locks" / "apt-sources.list",
        root / "locks" / "apt-sources.list",
    )
    # Do not let the real production snapshot age change mock update counts.
    set_apt_snapshot_age(root / "locks" / "apt-sources.list", 0)
    fake_bin = Path(directory) / "bin"
    fake_bin.mkdir()
    fake_curl = fake_bin / "curl"
    fake_curl.write_text(FAKE_CURL)
    fake_curl.chmod(0o755)
    env = os.environ.copy()
    env["PATH"] = f"{fake_bin}{os.pathsep}{env['PATH']}"
    return root, env


def run_check(root, env, *arguments):
    return subprocess.run(
        ["bash", str(root / "scripts" / "check-updates.sh"), *arguments],
        cwd=Path(root).parent,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )


def run_layout(root, env, *arguments):
    return subprocess.run(
        [
            "bash",
            str(root / "scripts" / "validate-vllm-source-layout.sh"),
            *arguments,
        ],
        cwd=Path(root).parent,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )


def parse_env(path):
    values = {}
    for line in path.read_text().splitlines():
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            values[key] = value
    return values


def test_target_vllm_requirements_are_applied():
    with tempfile.TemporaryDirectory() as directory:
        root, env = setup_case(directory)
        result = run_check(root, env, "--update")
        assert result.returncode == 0, result.stderr
        values = parse_env(root / "versions.env")
        assert values["VLLM_REF"] == "v0.26.0"
        assert values["FLASHINFER_REF"] == "v9.3.0.post2"
        assert values["TORCH_VERSION"] == "9.9.0"
        assert values["TORCHVISION_VERSION"] == "9.8.0"
        assert values["TORCHAUDIO_VERSION"] == "9.7.0"
        assert values["TRITON_VERSION"] == "9.6.0"
        assert values["TVM_FFI_VERSION"] == "9.6.0"
        assert values["TILELANG_VERSION"] == "9.5.0"
        assert values["NUMBA_VERSION"] == "9.4.0"
        assert values["QUACK_KERNELS_VERSION"] == "9.3.0"
        assert (root / "versions.env").stat().st_mode & 0o777 == 0o644
        assert "9 component(s) updated in versions.env" in result.stdout


def test_mistagged_stable_vllm_release_uses_release_name():
    with tempfile.TemporaryDirectory() as directory:
        root, env = setup_case(directory)
        env["FAKE_VLLM_TAG"] = "v0.33.0rc3"
        env["FAKE_VLLM_RELEASE_NAME"] = "v0.33.0"

        result = run_check(root, env, "--update")

        assert result.returncode == 0, result.stderr
        assert parse_env(root / "versions.env")["VLLM_REF"] == "v0.33.0"
        assert "latest=v0.33.0" in result.stdout


def test_mistagged_vllm_release_with_unrelated_name_fails_closed():
    with tempfile.TemporaryDirectory() as directory:
        root, env = setup_case(directory)
        env["FAKE_VLLM_TAG"] = "v0.33.0rc3"
        env["FAKE_VLLM_RELEASE_NAME"] = "v0.34.0"
        before = (root / "versions.env").read_bytes()

        result = run_check(root, env, "--update")

        assert result.returncode != 0
        assert "no stable tag matching its release metadata" in result.stderr
        assert (root / "versions.env").read_bytes() == before


def test_prerelease_vllm_release_is_not_promoted_by_stable_name():
    with tempfile.TemporaryDirectory() as directory:
        root, env = setup_case(directory)
        env["FAKE_VLLM_TAG"] = "v0.33.0rc3"
        env["FAKE_VLLM_RELEASE_NAME"] = "v0.33.0"
        env["FAKE_VLLM_RELEASE_PRERELEASE"] = "1"

        result = run_check(root, env, "--update")

        assert result.returncode != 0
        assert "not a stable release" in result.stderr


def test_vllm_source_layout_accepts_tags_and_resolved_commits():
    with tempfile.TemporaryDirectory() as directory:
        root, env = setup_case(directory)
        for tag in (
            "v0.26.0",
            "v0.26.0rc1",
            "v0.26.0.post1",
            "v0.26.0.post1-1",
        ):
            tag_result = run_layout(root, env, "--tag", tag)
            assert tag_result.returncode == 0, tag_result.stderr

        commit_result = run_layout(root, env, "--commit", "a" * 40)

        assert commit_result.returncode == 0, commit_result.stderr


def test_vllm_source_layout_rejects_missing_or_empty_helpers():
    for failure_key in (
        "FAKE_MISSING_VLLM_HELPER",
        "FAKE_EMPTY_VLLM_HELPER",
    ):
        for helper in ("tools/build_rust.sh", "tools/use_existing_torch.py"):
            with tempfile.TemporaryDirectory() as directory:
                root, env = setup_case(directory)
                env[failure_key] = helper
                result = run_layout(root, env, "--tag", "v0.26.0")

                assert result.returncode != 0
                assert helper in result.stderr
                assert "source layout mismatch" in result.stderr


def test_vllm_source_layout_rejects_invalid_refs_and_fetch_failures():
    with tempfile.TemporaryDirectory() as directory:
        root, env = setup_case(directory)
        for arguments in (
            ("--tag", "v0.26.0/../../untrusted"),
            ("--commit", "not-a-commit"),
        ):
            result = run_layout(root, env, *arguments)
            assert result.returncode != 0
            assert "Invalid vLLM" in result.stderr

        env["FAKE_FAIL_RAW"] = "1"
        result = run_layout(root, env, "--commit", "a" * 40)
        assert result.returncode != 0
        assert "source layout mismatch" in result.stderr


def test_monitor_rejects_an_update_with_missing_vllm_helper():
    with tempfile.TemporaryDirectory() as directory:
        root, env = setup_case(directory)
        env["FAKE_VLLM_TAG"] = "v0.26.1"
        env["FAKE_MISSING_VLLM_HELPER"] = "tools/build_rust.sh"
        before = (root / "versions.env").read_bytes()

        result = run_check(root, env, "--update")

        assert result.returncode != 0
        assert "source layout mismatch" in result.stderr
        assert (root / "versions.env").read_bytes() == before


def test_quack_aligns_to_vllm_pin_on_update():
    # Regression: when VLLM_REF bumps, vLLM's quack-kernels pin can change. If
    # QUACK_KERNELS_VERSION stays stale, bump.sh's runtime lock resolution
    # becomes unsatisfiable (quack-kernels==X vs the stale seed). The monitor
    # must align QUACK_KERNELS_VERSION to vLLM's pin.
    with tempfile.TemporaryDirectory() as directory:
        root, env = setup_case(directory)
        env["FAKE_REQUIREMENTS"] = """torch==2.11.0
torchvision==0.26.0
torchaudio==2.11.0
apache-tvm-ffi==0.1.10
tilelang==0.1.9
numba==0.65.0
flashinfer-python==0.6.14
quack-kernels==0.6.2"""
        result = run_check(root, env, "--update")
        assert result.returncode == 0, result.stderr
        values = parse_env(root / "versions.env")
        assert values["QUACK_KERNELS_VERSION"] == "0.6.2"
        assert "QuACK kernels (QUACK_KERNELS_VERSION)" in result.stdout


def test_instanttensor_update_respects_vllm_floor():
    # Regression: vLLM 0.32.0 raised instanttensor's minimum from 0.1.9 to
    # 0.2.2. The monitor must update the exact runtime seed before bump.sh
    # resolves the generated lockfile.
    with tempfile.TemporaryDirectory() as directory:
        root, env = setup_case(directory)
        env["FAKE_REQUIREMENTS"] = MONITOR_FIXTURE_REQUIREMENTS.replace(
            "instanttensor>=0.1.9", "instanttensor>=0.2.2"
        )
        env["FAKE_INSTANTTENSOR_VERSION"] = "0.2.2"
        env["FAKE_INSTANTTENSOR_RELEASES"] = "0.1.9,0.2.2"

        result = run_check(root, env, "--update")

        assert result.returncode == 0, result.stderr
        assert parse_env(root / "versions.env")["INSTANTTENSOR_VERSION"] == "0.2.2"
        assert "instanttensor (INSTANTTENSOR_VERSION)" in result.stdout


def test_instanttensor_missing_requirement_is_not_bumped():
    with tempfile.TemporaryDirectory() as directory:
        root, env = setup_case(directory)
        before = (root / "versions.env").read_bytes()

        result = run_check(root, env)

        assert result.returncode == 0, result.stderr
        assert "instanttensor (INSTANTTENSOR_VERSION)" in result.stdout
        assert "not declared by vLLM - not tracked" in result.stdout
        assert (root / "versions.env").read_bytes() == before


def test_instanttensor_duplicate_requirements_fail_closed():
    with tempfile.TemporaryDirectory() as directory:
        root, env = setup_case(directory)
        env["FAKE_COMMON_REQUIREMENTS"] = (
            "transformers>=4.45.0\ninstanttensor>=0.1.9"
        )
        env["FAKE_REQUIREMENTS"] = "instanttensor>=0.2.2"
        before = (root / "versions.env").read_bytes()

        result = run_check(root, env, "--update")

        assert result.returncode != 0
        assert "multiple requirements found for instanttensor" in result.stderr
        assert (root / "versions.env").read_bytes() == before


def test_instanttensor_without_compatible_release_fails_closed():
    with tempfile.TemporaryDirectory() as directory:
        root, env = setup_case(directory)
        env["FAKE_REQUIREMENTS"] = "instanttensor>=6.0.0,<6.1.0"
        env["FAKE_INSTANTTENSOR_VERSION"] = "5.18.0"
        env["FAKE_INSTANTTENSOR_RELEASES"] = "5.17.0,5.18.0"
        before = (root / "versions.env").read_bytes()

        result = run_check(root, env, "--update")

        assert result.returncode != 0
        assert "no stable release satisfying the vLLM requirement" in result.stderr
        assert (root / "versions.env").read_bytes() == before


def test_instanttensor_unsupported_requirement_fails_closed():
    with tempfile.TemporaryDirectory() as directory:
        root, env = setup_case(directory)
        env["FAKE_REQUIREMENTS"] = "instanttensor>="

        result = run_check(root, env)

        assert result.returncode != 0
        assert "unsupported requirement specifier" in result.stderr


def test_b12x_uses_overrides_only_when_needed_and_follows_upstream_by_default():
    source_versions = (SOURCE_ROOT / "versions.env").read_text(encoding="utf-8")
    source_b12x = parse_env(SOURCE_ROOT / "versions.env")["B12X_VERSION"]

    with tempfile.TemporaryDirectory() as directory:
        root, env = setup_case(
            directory,
            source_versions.replace(
                f"B12X_VERSION={source_b12x}", "B12X_VERSION=1.3.0"
            ),
        )
        result = run_check(root, env, "--update")

        assert result.returncode == 0, result.stderr
        assert parse_env(root / "versions.env")["B12X_VERSION"] == "1.5.0"
        assert "B12X (B12X_VERSION)" in result.stdout

    with tempfile.TemporaryDirectory() as directory:
        root, env = setup_case(directory, source_versions)
        env["FAKE_VLLM_TAG"] = "v0.31.0"
        result = run_check(root, env)

        assert result.returncode == 0, result.stderr
        assert "(vLLM extra=1.3.0)" in result.stdout
        assert "follows vLLM extra" not in result.stdout

    with tempfile.TemporaryDirectory() as directory:
        root, env = setup_case(directory, source_versions)
        env["FAKE_VLLM_TAG"] = "v0.33.0"
        env["FAKE_B12X_SETUP"] = (
            "setup(name='vllm', extras_require={'b12x': ['b12x==1.4.0']})"
        )
        result = run_check(root, env, "--update")

        assert result.returncode == 0, result.stderr
        assert parse_env(root / "versions.env")["B12X_VERSION"] == "1.4.0"
        assert "B12X (B12X_VERSION)" in result.stdout

    with tempfile.TemporaryDirectory() as directory:
        root, env = setup_case(directory, source_versions)
        env["FAKE_B12X_SETUP"] = "setup(name='vllm', extras_require={})"
        before = (root / "versions.env").read_bytes()
        result = run_check(root, env, "--update")

        assert result.returncode != 0
        assert "Could not determine the B12X version" in result.stderr
        assert (root / "versions.env").read_bytes() == before


def test_vllm_032_update_follows_the_reviewed_upstream_b12x_pin():
    with tempfile.TemporaryDirectory() as directory:
        root, env = setup_case(directory)
        env["FAKE_VLLM_TAG"] = "v0.32.0"
        env["FAKE_B12X_SETUP"] = (
            "setup(name='vllm', extras_require={'b12x': ['b12x==1.5.1']})"
        )
        env["FAKE_REQUIREMENTS"] = MONITOR_FIXTURE_REQUIREMENTS.replace(
            "instanttensor>=0.1.9", "instanttensor>=0.2.2"
        )
        env["FAKE_INSTANTTENSOR_VERSION"] = "0.2.2"
        env["FAKE_INSTANTTENSOR_RELEASES"] = "0.1.9,0.2.2"

        result = run_check(root, env, "--update")

        assert result.returncode == 0, result.stderr
        values = parse_env(root / "versions.env")
        assert values["VLLM_REF"] == "v0.32.0"
        assert values["B12X_VERSION"] == "1.5.1"
        assert values["INSTANTTENSOR_VERSION"] == "0.2.2"
        assert "compatible=1.5.1 (vLLM extra=1.5.1)" in result.stdout
        validation = subprocess.run(
            [
                "python3",
                str(root / "scripts" / "versions_env.py"),
                str(root / "versions.env"),
            ],
            cwd=Path(directory),
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert validation.returncode == 0, validation.stderr


def test_declared_b12x_version_overrides_the_inherited_monitor_value():
    with tempfile.TemporaryDirectory() as directory:
        root, env = setup_case(directory)
        env["B12X_VERSION"] = "99.99.99"
        env["FAKE_B12X_SETUP"] = (
            "setup(name='vllm', extras_require={'b12x': ['b12x==1.3.0']})"
        )

        result = run_check(root, env, "--update")

        assert result.returncode == 0, result.stderr
        assert "B12X (B12X_VERSION)" in result.stdout
        assert parse_env(root / "versions.env")["B12X_VERSION"] == "1.5.0"


def test_transformers_drift_is_detected_and_bumped():
    # Root-cause regression for issue 105/97: transformers is a floor-only vLLM
    # dep (transformers>=X) with no authoritative pin, so a stale runtime-lock
    # seed was invisible to the monitor and the image drifted behind newer
    # model-architecture config support (gemma4_unified). With transformers as
    # an explicit monitored seed, a newer PyPI release must be detected and
    # written to versions.env so run-bump regenerates the runtime lock.
    with tempfile.TemporaryDirectory() as directory:
        root, env = setup_case(directory)
        env["FAKE_VLLM_TAG"] = "v0.26.0"
        env["FAKE_CURRENT_REQUIREMENTS"] = "1"
        assert parse_env(root / "versions.env")["TRANSFORMERS_VERSION"] == "5.8.1"
        env["FAKE_TRANSFORMERS_VERSION"] = "5.16.1"
        result = run_check(root, env, "--update")
        assert result.returncode == 0, result.stderr
        values = parse_env(root / "versions.env")
        assert values["TRANSFORMERS_VERSION"] == "5.16.1"
        assert "Transformers (TRANSFORMERS_VERSION)" in result.stdout


def test_transformers_update_respects_vllm_upper_bound():
    with tempfile.TemporaryDirectory() as directory:
        root, env = setup_case(directory)
        versions_path = root / "versions.env"
        versions_text = versions_path.read_text(encoding="utf-8").replace(
            "TRANSFORMERS_VERSION=5.8.1",
            "TRANSFORMERS_VERSION=5.18.0",
            1,
        ).replace("VLLM_REF=v0.26.0", "VLLM_REF=v0.31.0", 1)
        versions_path.write_text(versions_text, encoding="utf-8")
        env["FAKE_VLLM_TAG"] = "v0.31.0"
        env["FAKE_COMMON_REQUIREMENTS"] = "transformers >= 5.10.4, < 5.18.0"
        env["FAKE_TRANSFORMERS_VERSION"] = "5.18.0"
        env["FAKE_TRANSFORMERS_RELEASES"] = "5.10.4,5.16.1,5.17.0,5.18.0,5.19.0rc1"

        before = (root / "versions.env").read_bytes()
        result = run_check(root, env)
        assert result.returncode == 0, result.stderr
        assert "compatible=5.17.0" in result.stdout
        assert "vLLM: >= 5.10.4, < 5.18.0" in result.stdout
        assert (root / "versions.env").read_bytes() == before

        result = run_check(root, env, "--update")
        assert result.returncode == 0, result.stderr
        assert parse_env(root / "versions.env")["TRANSFORMERS_VERSION"] == "5.17.0"


def test_transformers_compatible_pin_is_current_even_when_pypi_is_newer():
    with tempfile.TemporaryDirectory() as directory:
        root, env = setup_case(directory)
        versions_path = root / "versions.env"
        versions_text = versions_path.read_text(encoding="utf-8").replace(
            "TRANSFORMERS_VERSION=5.8.1",
            "TRANSFORMERS_VERSION=5.17.0",
            1,
        ).replace("VLLM_REF=v0.26.0", "VLLM_REF=v0.31.0", 1)
        versions_path.write_text(versions_text, encoding="utf-8")
        env["FAKE_VLLM_TAG"] = "v0.31.0"
        env["FAKE_COMMON_REQUIREMENTS"] = "transformers>=5.10.4,<5.18.0"
        env["FAKE_TRANSFORMERS_VERSION"] = "5.18.0"
        env["FAKE_TRANSFORMERS_RELEASES"] = "5.10.4,5.17.0,5.18.0"

        result = run_check(root, env)
        assert result.returncode == 0, result.stderr
        assert "satisfies vLLM: >=5.10.4,<5.18.0" in result.stdout
        assert "OK      Transformers (TRANSFORMERS_VERSION)" in result.stdout


def test_transformers_requirement_with_no_compatible_release_fails_closed():
    with tempfile.TemporaryDirectory() as directory:
        root, env = setup_case(directory)
        env["FAKE_COMMON_REQUIREMENTS"] = "transformers>=6.0.0,<6.1.0"
        env["FAKE_TRANSFORMERS_VERSION"] = "5.18.0"
        env["FAKE_TRANSFORMERS_RELEASES"] = "5.17.0,5.18.0"
        before = (root / "versions.env").read_bytes()

        result = run_check(root, env, "--update")
        assert result.returncode != 0
        assert "no stable release satisfying the vLLM requirement" in result.stderr
        assert (root / "versions.env").read_bytes() == before


def test_transformers_unsupported_requirement_fails_closed():
    with tempfile.TemporaryDirectory() as directory:
        root, env = setup_case(directory)
        env["FAKE_COMMON_REQUIREMENTS"] = "transformers>="
        env["FAKE_TRANSFORMERS_VERSION"] = "5.18.0"
        env["FAKE_TRANSFORMERS_RELEASES"] = "5.10.0,5.18.0"

        result = run_check(root, env)
        assert result.returncode != 0
        assert "unsupported requirement specifier" in result.stderr


def test_transformers_compatible_release_operator_uses_correct_upper_bound():
    with tempfile.TemporaryDirectory() as directory:
        root, env = setup_case(directory)
        versions_path = root / "versions.env"
        versions_text = versions_path.read_text(encoding="utf-8").replace(
            "VLLM_REF=v0.26.0",
            "VLLM_REF=v0.31.0",
            1,
        )
        versions_path.write_text(versions_text, encoding="utf-8")
        env["FAKE_VLLM_TAG"] = "v0.31.0"
        env["FAKE_COMMON_REQUIREMENTS"] = "transformers~=5.10.4"
        env["FAKE_TRANSFORMERS_VERSION"] = "5.11.0"
        env["FAKE_TRANSFORMERS_RELEASES"] = "5.10.4,5.10.9,5.11.0"

        result = run_check(root, env, "--update")
        assert result.returncode == 0, result.stderr
        assert parse_env(root / "versions.env")["TRANSFORMERS_VERSION"] == "5.10.9"


def test_repository_version_drift_does_not_change_fixture_results():
    with tempfile.TemporaryDirectory() as directory:
        source_versions = (SOURCE_ROOT / "versions.env").read_text(
            encoding="utf-8"
        )
        current_uv = parse_env(SOURCE_ROOT / "versions.env")["UV_VERSION"]
        source_versions = source_versions.replace(
            f"UV_VERSION={current_uv}",
            "UV_VERSION=0.12.0",
            1,
        )
        root, env = setup_case(directory, source_versions)

        assert parse_env(root / "versions.env")["UV_VERSION"] == "0.11.32"
        result = run_check(root, env, "--update")

        assert result.returncode == 0, result.stderr
        assert "9 component(s) updated in versions.env" in result.stdout


def test_every_monitored_repository_value_is_normalized():
    with tempfile.TemporaryDirectory() as directory:
        source_versions = (SOURCE_ROOT / "versions.env").read_text(
            encoding="utf-8"
        )
        source_values = parse_env(SOURCE_ROOT / "versions.env")
        for key in MONITOR_POLICY.ALLOWED_UPDATE_KEYS:
            if key == "CUDA_BASE_DIGEST":
                drifted = "sha256:" + "9" * 64
            elif key == "NCCL_REF":
                drifted = "v88.77.66-1"
            elif key.endswith("_REF"):
                drifted = "v88.77.66"
            else:
                drifted = "88.77.66"
            source_versions = source_versions.replace(
                f"{key}={source_values[key]}",
                f"{key}={drifted}",
                1,
            )

        root, _ = setup_case(directory, source_versions)

        values = parse_env(root / "versions.env")
        for key, expected in MONITOR_FIXTURE_BASELINE.items():
            assert values[key] == expected


def test_fixture_preserves_non_monitored_values_and_structure():
    with tempfile.TemporaryDirectory() as directory:
        source_versions = (SOURCE_ROOT / "versions.env").read_text(
            encoding="utf-8"
        )
        current_ray = parse_env(SOURCE_ROOT / "versions.env")["RAY_VERSION"]
        source_versions = source_versions.replace(
            f"RAY_VERSION={current_ray}",
            "RAY_VERSION=88.77.66",
            1,
        )
        root, _ = setup_case(directory, source_versions)
        normalized = (root / "versions.env").read_text(encoding="utf-8")

        assert parse_env(root / "versions.env")["RAY_VERSION"] == "88.77.66"
        source_non_values = [
            line for line in source_versions.splitlines()
            if not any(
                line.startswith(f"{key}=")
                for key in MONITOR_POLICY.ALLOWED_UPDATE_KEYS
            )
        ]
        normalized_non_values = [
            line for line in normalized.splitlines()
            if not any(
                line.startswith(f"{key}=")
                for key in MONITOR_POLICY.ALLOWED_UPDATE_KEYS
            )
        ]
        assert normalized_non_values == source_non_values


def test_dry_run_does_not_write_versions():
    with tempfile.TemporaryDirectory() as directory:
        root, env = setup_case(directory)
        before = (root / "versions.env").read_bytes()
        result = run_check(root, env)
        assert result.returncode == 0, result.stderr
        assert "have updates available" in result.stdout
        assert (root / "versions.env").read_bytes() == before


def test_valid_update_crosses_fresh_runner_policy():
    with tempfile.TemporaryDirectory() as directory:
        root, env = setup_case(directory)
        base = Path(directory) / "trusted-versions.env"
        base.write_bytes((root / "versions.env").read_bytes())

        result = run_check(root, env, "--update")
        assert result.returncode == 0, result.stderr

        validation = subprocess.run(
            [
                "python3",
                str(root / "scripts" / "validate-monitor-update.py"),
                str(base),
                str(root / "versions.env"),
            ],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert validation.returncode == 0, validation.stderr
        assert "Validated release monitor changes" in validation.stdout


def test_detected_updates_are_published_in_release_notes():
    with tempfile.TemporaryDirectory() as directory:
        root, env = setup_case(directory)
        release_note_keys = {
            key for key, _ in VERSIONS_DIFF.COMPONENTS
        }
        assert MONITOR_POLICY.ALLOWED_UPDATE_KEYS <= release_note_keys
        shutil.copy2(
            SOURCE_ROOT / "scripts" / "generate-release-notes.sh",
            root / "scripts" / "generate-release-notes.sh",
        )
        shutil.copy2(
            SOURCE_ROOT / "scripts" / "versions_diff.py",
            root / "scripts" / "versions_diff.py",
        )

        def git(*arguments):
            result = subprocess.run(
                ["git", *arguments],
                cwd=root,
                capture_output=True,
                text=True,
            )
            assert result.returncode == 0, result.stderr
            return result

        git("init", "-b", "main")
        git("config", "user.name", "Integration Test")
        git("config", "user.email", "test@example.invalid")
        git("add", ".")
        git("commit", "-m", "previous release")
        git("tag", "v0.26.0-gb10.0")
        previous = parse_env(root / "versions.env")

        result = run_check(root, env, "--update")
        assert result.returncode == 0, result.stderr

        current = parse_env(root / "versions.env")
        changes = VERSIONS_DIFF.diff_env_dicts(previous, current)
        monitored_changes = {
            key: change
            for key, change in changes.items()
            if key in MONITOR_POLICY.ALLOWED_UPDATE_KEYS
        }
        assert monitored_changes
        assert set(monitored_changes) <= {
            key for key, _ in VERSIONS_DIFF.COMPONENTS
        }

        git("add", "versions.env")
        git("commit", "-m", "detected update")
        current_sha = git("rev-parse", "HEAD").stdout.strip()
        git("tag", "v0.26.0-gb10.1")

        release_env = env.copy()
        release_env.update({
            "TAG": "v0.26.0-gb10.1",
            "GITHUB_SHA": current_sha,
        })
        notes = subprocess.run(
            ["bash", str(root / "scripts" / "generate-release-notes.sh")],
            cwd=root,
            env=release_env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert notes.returncode == 0, notes.stderr
        for key, (old_value, new_value) in monitored_changes.items():
            label = VERSIONS_DIFF.COMPONENT_LABELS[key]
            assert f"**{label}**: {old_value} -> {new_value}" in notes.stdout

        scenario_values = {
            "CUDA_BASE_DIGEST": "sha256:" + "2" * 64,
            "FLASHINFER_REF": "v0.6.16.post3",
            "NCCL_REF": "v2.30.8-1",
            "VLLM_REF": "v0.27.0",
        }
        for scenario_number, key in enumerate(
            sorted(MONITOR_POLICY.ALLOWED_UPDATE_KEYS), start=2
        ):
            if key not in scenario_values:
                scenario_values[key] = "99.99.99"
            old_value = current[key]
            new_value = scenario_values[key]
            assert old_value != new_value
            versions = root / "versions.env"
            replace = f"{key}={old_value}"
            assert replace in versions.read_text()
            versions.write_text(
                versions.read_text().replace(
                    replace, f"{key}={new_value}", 1
                )
            )
            git("add", "versions.env")
            git("commit", "-m", f"change {key}")
            current_sha = git("rev-parse", "HEAD").stdout.strip()
            tag = f"v0.26.0-gb10.{scenario_number}"
            git("tag", tag)

            release_env.update({"TAG": tag, "GITHUB_SHA": current_sha})
            notes = subprocess.run(
                ["bash", str(root / "scripts" / "generate-release-notes.sh")],
                cwd=root,
                env=release_env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            assert notes.returncode == 0, notes.stderr
            label = VERSIONS_DIFF.COMPONENT_LABELS[key]
            assert f"**{label}**: {old_value} -> {new_value}" in notes.stdout
            current[key] = new_value


def test_current_stack_reports_no_updates():
    with tempfile.TemporaryDirectory() as directory:
        root, env = setup_case(directory)
        env["FAKE_VLLM_TAG"] = "v0.26.0"
        env["FAKE_CURRENT_REQUIREMENTS"] = "1"
        result = run_check(root, env)
        assert result.returncode == 0, result.stderr
        assert "All components are current" in result.stdout, result.stdout


def test_x86_only_triton_requirement_is_rejected_for_arm64():
    with tempfile.TemporaryDirectory() as directory:
        root, env = setup_case(directory)
        env["FAKE_VLLM_TAG"] = "v0.26.0"
        env["FAKE_CURRENT_REQUIREMENTS"] = "1"
        env["FAKE_TRITON_REQUIREMENT"] = (
            'triton==3.6.0; platform_system == "Linux" and '
            'platform_machine == "x86_64"'
        )
        result = run_check(root, env, "--update")
        assert result.returncode != 0
        assert "must have one applicable exact or compatible Triton dependency" in result.stderr


def test_torch_wheel_selection_fails_closed():
    scenarios = {
        "missing arm64 wheel": (
            '<a href="torch-2.11.0%2Bcu130-cp312-cp312-manylinux_2_28_x86_64.whl" '
            'data-core-metadata="sha256:x">x86</a>'
        ),
        "missing PEP 658 metadata": (
            '<a href="torch-2.11.0%2Bcu130-cp312-cp312-manylinux_2_28_aarch64.whl">'
            "arm64</a>"
        ),
        "duplicate arm64 wheels": (
            '<a href="torch-2.11.0%2Bcu130-cp312-cp312-manylinux_2_28_aarch64.whl" '
            'data-core-metadata="sha256:a">first</a>\n'
            '<a href="mirror/torch-2.11.0%2Bcu130-cp312-cp312-manylinux_2_28_aarch64.whl" '
            'data-core-metadata="sha256:b">second</a>'
        ),
    }
    for reason, index_html in scenarios.items():
        with tempfile.TemporaryDirectory() as directory:
            root, env = setup_case(directory)
            env["FAKE_VLLM_TAG"] = "v0.26.0"
            env["FAKE_CURRENT_REQUIREMENTS"] = "1"
            env["FAKE_TORCH_INDEX_HTML"] = index_html
            result = run_check(root, env)
            assert result.returncode != 0, reason
            assert "Could not identify one Python 3.12 arm64 Torch wheel" in result.stderr


def test_torch_metadata_failures_are_fatal():
    scenarios = {
        "missing Triton dependency": "Metadata-Version: 2.4",
        "non-exact Triton dependency": "Requires-Dist: triton>=3.6.0",
        "wrong architecture": (
            'Requires-Dist: triton==3.6.0; platform_machine == "x86_64"'
        ),
        "excluded Python": (
            'Requires-Dist: triton==3.6.0; python_version >= "3.15"'
        ),
        "unsupported marker expression": (
            'Requires-Dist: triton==3.6.0; platform_system == "Linux" or '
            'platform_machine == "aarch64"'
        ),
        "conflicting applicable pins": (
            "Requires-Dist: triton==3.6.0\n"
            "Requires-Dist: triton==3.7.1"
        ),
    }
    for reason, metadata in scenarios.items():
        with tempfile.TemporaryDirectory() as directory:
            root, env = setup_case(directory)
            env["FAKE_VLLM_TAG"] = "v0.26.0"
            env["FAKE_CURRENT_REQUIREMENTS"] = "1"
            env["FAKE_TORCH_METADATA"] = metadata
            result = run_check(root, env)
            assert result.returncode != 0, reason
            assert "must have one applicable exact or compatible Triton dependency" in result.stderr


def test_torch_metadata_fetch_failure_is_fatal():
    with tempfile.TemporaryDirectory() as directory:
        root, env = setup_case(directory)
        env["FAKE_VLLM_TAG"] = "v0.26.0"
        env["FAKE_CURRENT_REQUIREMENTS"] = "1"
        env["FAKE_FAIL_TORCH_METADATA"] = "1"
        result = run_check(root, env)
        assert result.returncode != 0


def test_one_applicable_triton_pin_is_selected():
    with tempfile.TemporaryDirectory() as directory:
        root, env = setup_case(directory)
        env["FAKE_VLLM_TAG"] = "v0.26.0"
        env["FAKE_CURRENT_REQUIREMENTS"] = "1"
        env["FAKE_TORCH_METADATA"] = (
            'Requires-Dist: triton==99.0.0; platform_machine == "x86_64"\n'
            'Requires-Dist: triton==3.6.0; platform_machine == "aarch64"\n'
            'Requires-Dist: triton==3.6.0; platform_system == "Linux"'
        )
        result = run_check(root, env)
        assert result.returncode == 0, result.stderr
        assert "All components are current" in result.stdout, result.stdout


def test_compatible_triton_requirement_selects_within_the_declared_range():
    with tempfile.TemporaryDirectory() as directory:
        root, env = setup_case(directory)
        env["FAKE_VLLM_TAG"] = "v0.26.0"
        env["FAKE_CURRENT_REQUIREMENTS"] = "1"
        env["FAKE_TRITON_REQUIREMENT"] = (
            'triton~=3.6.0; platform_system == "Linux" and '
            'python_version < "3.15"'
        )
        env["FAKE_TRITON_LATEST"] = "3.9.0"
        env["FAKE_TRITON_RELEASES"] = "3.6.0,3.6.1,3.9.0"

        result = run_check(root, env)

        assert result.returncode == 0, result.stderr
        assert "current=3.6.0              torch=3.6.1" in result.stdout


def test_configured_pytorch_index_variant_selects_matching_wheel():
    with tempfile.TemporaryDirectory() as directory:
        source_versions = (SOURCE_ROOT / "versions.env").read_text(encoding="utf-8")
        source_versions = source_versions.replace(
            "PYTORCH_INDEX_URL=https://download.pytorch.org/whl/cu130",
            "PYTORCH_INDEX_URL=https://download.pytorch.org/whl/cu131",
        )
        root, env = setup_case(directory, source_versions)
        env["FAKE_VLLM_TAG"] = "v0.26.0"
        env["FAKE_CURRENT_REQUIREMENTS"] = "1"
        env["FAKE_TORCH_INDEX_HTML"] = (
            '<a href="torch-2.11.0%2Bcu131-cp312-cp312-manylinux_2_28_aarch64.whl" '
            'data-core-metadata="sha256:a">arm64</a>'
        )
        result = run_check(root, env)
        assert result.returncode == 0, result.stderr
        assert "All components are current" in result.stdout, result.stdout


def test_standalone_triton_update_is_rejected():
    with tempfile.TemporaryDirectory() as directory:
        root, env = setup_case(directory)
        env["FAKE_VLLM_TAG"] = "v0.26.0"
        env["FAKE_CURRENT_REQUIREMENTS"] = "1"
        env["FAKE_TRITON_REQUIREMENT"] = (
            'triton==3.7.1; platform_system == "Linux" and '
            'platform_machine == "aarch64"'
        )
        before = (root / "versions.env").read_bytes()
        result = run_check(root, env, "--update")
        assert result.returncode != 0
        assert "Refusing to update Triton without a Torch update" in result.stderr
        assert (root / "versions.env").read_bytes() == before


def test_newer_prerelease_remains_the_dependency_target():
    with tempfile.TemporaryDirectory() as directory:
        root, env = setup_case(directory)
        env["FAKE_VLLM_TAG"] = "v0.26.0"
        versions = root / "versions.env"
        text = versions.read_text().replace("VLLM_REF=v0.26.0", "VLLM_REF=v0.27.0rc1")
        versions.write_text(text)
        result = run_check(root, env)
        assert result.returncode == 0, result.stderr
        assert "pinned to newer pre-release" in result.stdout
        assert "Fetching vLLM v0.27.0rc1 requirements" in result.stderr


def test_stale_apt_snapshot_reports_update_without_mutating_files():
    with tempfile.TemporaryDirectory() as directory:
        root, env = setup_case(directory)
        env["FAKE_VLLM_TAG"] = "v0.26.0"
        env["FAKE_CURRENT_REQUIREMENTS"] = "1"
        sources = root / "locks" / "apt-sources.list"
        set_apt_snapshot_age(sources, 65)
        before_sources = sources.read_bytes()
        versions = root / "versions.env"
        before_versions = versions.read_bytes()

        result = run_check(root, env)
        assert result.returncode == 0, result.stderr
        assert "1 component(s) have updates available" in result.stdout, result.stdout
        assert "security updates may be missing" in result.stdout, result.stdout
        assert "--bump-apt-snapshot" in result.stdout
        assert sources.read_bytes() == before_sources
        assert versions.read_bytes() == before_versions


def test_apt_snapshot_bump_only_updates_snapshot():
    with tempfile.TemporaryDirectory() as directory:
        root, env = setup_case(directory)
        env["FAKE_VLLM_TAG"] = "v0.26.0"
        env["FAKE_CURRENT_REQUIREMENTS"] = "1"
        sources = root / "locks" / "apt-sources.list"
        set_apt_snapshot_age(sources, 8)
        versions_before = (root / "versions.env").read_bytes()

        result = run_check(root, env, "--bump-apt-snapshot")
        assert result.returncode == 0, result.stderr
        today = datetime.now(timezone.utc).strftime("%Y%m%dT000000Z")
        assert today in sources.read_text()
        assert "snapshot advanced to today" in result.stdout
        assert (root / "versions.env").read_bytes() == versions_before
        assert sources.stat().st_mode & 0o777 == 0o644


def test_requirement_fetch_failure_is_fatal():
    with tempfile.TemporaryDirectory() as directory:
        root, env = setup_case(directory)
        env["FAKE_FAIL_RAW"] = "1"
        result = run_check(root, env)
        assert result.returncode != 0
        assert "Could not fetch vLLM common requirements" in result.stderr


def test_invalid_vllm_release_tag_is_fatal():
    with tempfile.TemporaryDirectory() as directory:
        root, env = setup_case(directory)
        env["FAKE_VLLM_TAG"] = "nightly"
        result = run_check(root, env)
        assert result.returncode != 0
        assert "no stable tag matching its release metadata" in result.stderr


def test_vllm_release_tag_cannot_inject_python():
    with tempfile.TemporaryDirectory() as directory:
        root, env = setup_case(directory)
        marker = Path(directory) / "python-injection-marker"
        env["ATTACK_MARKER"] = str(marker)
        env["FAKE_VLLM_TAG"] = (
            "v0.26.1');__import__('pathlib').Path("
            "__import__('os').environ['ATTACK_MARKER']).write_text('owned');#"
        )
        before = (root / "versions.env").read_bytes()

        result = run_check(root, env, "--update")

        assert result.returncode != 0
        assert not marker.exists()
        assert (root / "versions.env").read_bytes() == before


def test_release_tag_cannot_inject_sed_commands():
    with tempfile.TemporaryDirectory() as directory:
        root, env = setup_case(directory)
        marker = Path(directory) / "sed-injection-marker"
        env["FAKE_NCCL_TAG"] = f"v2.30.8-1|w {marker}"
        before = (root / "versions.env").read_bytes()

        result = run_check(root, env, "--update")

        assert result.returncode != 0
        assert "Rejected unsafe NCCL_REF candidate" in result.stderr
        assert not marker.exists()
        assert (root / "versions.env").read_bytes() == before


def test_requirement_value_metacharacters_are_rejected():
    with tempfile.TemporaryDirectory() as directory:
        root, env = setup_case(directory)
        env["FAKE_REQUIREMENTS"] = """torch==9.9.0
torchvision==9.8.0
torchaudio==9.7.0
apache-tvm-ffi==9.6.0
tilelang==9.5.0|e
numba==9.4.0
flashinfer-python==9.3.0"""
        before = (root / "versions.env").read_bytes()

        result = run_check(root, env, "--update")

        assert result.returncode != 0
        assert "Rejected unsafe TILELANG_VERSION candidate" in result.stderr
        assert (root / "versions.env").read_bytes() == before


def test_upstream_failure_is_fatal():
    with tempfile.TemporaryDirectory() as directory:
        root, env = setup_case(directory)
        env["FAKE_FAIL_ALL"] = "1"
        result = run_check(root, env)
        assert result.returncode != 0


def test_mutating_modes_are_mutually_exclusive():
    with tempfile.TemporaryDirectory() as directory:
        root, env = setup_case(directory)
        result = run_check(root, env, "--update", "--bump-apt-snapshot")
        assert result.returncode != 0
        assert "Choose either" in result.stderr


def main():
    tests = [
        test_target_vllm_requirements_are_applied,
        test_vllm_source_layout_accepts_tags_and_resolved_commits,
        test_vllm_source_layout_rejects_missing_or_empty_helpers,
        test_vllm_source_layout_rejects_invalid_refs_and_fetch_failures,
        test_monitor_rejects_an_update_with_missing_vllm_helper,
        test_repository_version_drift_does_not_change_fixture_results,
        test_every_monitored_repository_value_is_normalized,
        test_fixture_preserves_non_monitored_values_and_structure,
        test_dry_run_does_not_write_versions,
        test_valid_update_crosses_fresh_runner_policy,
        test_detected_updates_are_published_in_release_notes,
        test_current_stack_reports_no_updates,
        test_x86_only_triton_requirement_is_rejected_for_arm64,
        test_torch_wheel_selection_fails_closed,
        test_torch_metadata_failures_are_fatal,
        test_torch_metadata_fetch_failure_is_fatal,
        test_one_applicable_triton_pin_is_selected,
        test_configured_pytorch_index_variant_selects_matching_wheel,
        test_standalone_triton_update_is_rejected,
        test_newer_prerelease_remains_the_dependency_target,
        test_stale_apt_snapshot_reports_update_without_mutating_files,
        test_apt_snapshot_bump_only_updates_snapshot,
        test_requirement_fetch_failure_is_fatal,
        test_invalid_vllm_release_tag_is_fatal,
        test_vllm_release_tag_cannot_inject_python,
        test_release_tag_cannot_inject_sed_commands,
        test_requirement_value_metacharacters_are_rejected,
        test_upstream_failure_is_fatal,
        test_mutating_modes_are_mutually_exclusive,
        test_quack_aligns_to_vllm_pin_on_update,
        test_instanttensor_update_respects_vllm_floor,
        test_instanttensor_missing_requirement_is_not_bumped,
        test_instanttensor_duplicate_requirements_fail_closed,
        test_instanttensor_without_compatible_release_fails_closed,
        test_instanttensor_unsupported_requirement_fails_closed,
        test_b12x_uses_overrides_only_when_needed_and_follows_upstream_by_default,
        test_vllm_032_update_follows_the_reviewed_upstream_b12x_pin,
        test_declared_b12x_version_overrides_the_inherited_monitor_value,
        test_transformers_drift_is_detected_and_bumped,
        test_transformers_update_respects_vllm_upper_bound,
        test_transformers_compatible_pin_is_current_even_when_pypi_is_newer,
        test_transformers_requirement_with_no_compatible_release_fails_closed,
        test_transformers_unsupported_requirement_fails_closed,
        test_transformers_compatible_release_operator_uses_correct_upper_bound,
    ]
    for test in tests:
        test()
        print(f"PASS: {test.__name__}")
    print(f"All {len(tests)} check-updates tests passed!")


if __name__ == "__main__":
    main()
