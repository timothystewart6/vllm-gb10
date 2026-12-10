#!/usr/bin/env python3
"""Verify package indexes stay aligned across lock generation and image builds."""

import re
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent


def read(path):
    return (ROOT / path).read_text()


def env_value(name):
    match = re.search(rf"^{re.escape(name)}=(.+)$", read("versions.env"), re.MULTILINE)
    assert match, f"{name} is missing from versions.env"
    return match.group(1)


def test_flashinfer_index_is_an_explicit_build_input():
    assert env_value("FLASHINFER_INDEX_URL") == "https://flashinfer.ai/whl"

    build_args = read("scripts/build-args.sh")
    assert "_arg FLASHINFER_INDEX_URL" in build_args

    workflow = read(".github/workflows/build-image.yaml")
    assert (
        "FLASHINFER_INDEX_URL=${{ env.FLASHINFER_INDEX_URL }}" in workflow
    )


def test_lock_generation_and_runtime_use_the_same_indexes():
    bump = read("scripts/bump.sh")
    dockerfile = read("Dockerfile")

    assert bump.count('--extra-index-url "${FLASHINFER_INDEX_URL}"') == 2
    assert dockerfile.count("--extra-index-url ${FLASHINFER_INDEX_URL}") == 1

    assert "ARG FLASHINFER_INDEX_URL" in dockerfile


def test_quack_is_pinned_for_cutlass_dsl_compatibility():
    # QuACK must stay aligned to vLLM's quack-kernels pin for the CUTLASS DSL
    # / FA4 MSA. The release monitor keeps QUACK_KERNELS_VERSION in sync with
    # VLLM_REF, so this enforces that wiring rather than a snapshot version.
    assert env_value("QUACK_KERNELS_VERSION")

    bump = read("scripts/bump.sh")
    assert "quack-kernels==${QUACK_KERNELS_VERSION}" in bump

    monitor = read("scripts/check-updates.sh")
    assert 'vllm_pin "quack-kernels"' in monitor
    assert 'update_env "QUACK_KERNELS_VERSION"' in monitor


def test_transformers_is_a_monitored_runtime_seed():
    # Transformers is a monitored runtime seed. The update checker selects the
    # newest release that satisfies the range in vLLM common requirements.
    assert env_value("TRANSFORMERS_VERSION")

    bump = read("scripts/bump.sh")
    assert "transformers==${TRANSFORMERS_VERSION}" in bump

    monitor = read("scripts/check-updates.sh")
    assert 'curl -fsSL "${base}/requirements/common.txt"' in monitor
    assert 'vllm_requirement "transformers"' in monitor
    assert 'pypi_latest_compatible "transformers"' in monitor
    assert 'pypi_latest "transformers"' in monitor


def test_b12x_is_no_longer_a_standalone_runtime_seed():
    # b12x is bundled inside flashinfer-python, so it is no longer a
    # first-class versions.env seed and must not be part of lock generation,
    # update detection, or build metadata. It stays importable at runtime
    # through flashinfer, which smoke-test.sh still checks.
    bump = read("scripts/bump.sh")
    monitor = read("scripts/check-updates.sh")
    build_args = read("scripts/build-args.sh")
    metadata = read("scripts/render-metadata.sh")

    assert "b12x==" not in bump
    runtime_section = bump.split("# 9. Generate locks/python-runtime.txt", 1)[1]
    runtime_section = runtime_section.split("uv pip compile", 1)[0]
    assert 'flashinfer-python[b12x]==${FLASHINFER_REF#v}' in runtime_section.splitlines()
    assert "B12X_VERSION" not in bump
    assert "B12X_VERSION" not in monitor
    assert "B12X_VERSION" not in build_args
    assert "b12x" not in metadata


def test_vllm_audio_extra_is_a_runtime_seed():
    # vLLM publishes these as its audio extra. Keep them in the runtime seed
    # so the generated lock installs the modules used to decode and resample
    # audio request inputs.
    bump = read("scripts/bump.sh")
    runtime_section = bump.split("# 9. Generate locks/python-runtime.txt", 1)[1]
    runtime_section = runtime_section.split("uv pip compile", 1)[0]
    expected = (
        "av",
        "scipy",
        "soundfile",
        "soxr",
        "mistral_common[audio]",
    )
    for requirement in expected:
        assert f"\n{requirement}\n" in runtime_section


def test_instanttensor_supports_vllm_copy_api():
    assert env_value("INSTANTTENSOR_VERSION")

    bump = read("scripts/bump.sh")
    assert "instanttensor==${INSTANTTENSOR_VERSION}" in bump

    monitor = read("scripts/check-updates.sh")
    assert 'vllm_requirement "instanttensor"' in monitor
    assert 'pypi_latest_compatible "instanttensor"' in monitor
    assert 'update_env "INSTANTTENSOR_VERSION"' in monitor


def test_random_lock_paths_are_normalized():
    bump = read("scripts/bump.sh")
    assert bump.count('scripts/normalize-lockfile.py"') == 5
    assert '"/tmp/vllm-gb10-build.in"' in bump
    assert '"/tmp/vllm-gb10-runtime.in"' in bump
    for lockfile in (
        "python-bootstrap.txt",
        "python-build.txt",
        "python-runtime.txt",
    ):
        assert f'"locks/{lockfile}"' in bump


def test_build_revision_comparison_uses_trusted_main_schema_roles():
    bump = read("scripts/bump.sh")
    assert "_MAIN_VERSIONS=" in bump
    assert 'OLD_GB10_BUILD="$(_main_get GB10_BUILD)"' in bump
    assert "--list-build-inputs increment" in bump
    assert 'python3 "${REPO_ROOT}/scripts/compute-gb10-build.py"' in bump


def test_libdw_dev_is_present_for_deepgemm_build():
    # vLLM v0.30.0 builds DeepGEMM, whose DeepJIT submodule includes
    # <elfutils/libdwfl.h>. That header ships in libdw-dev. Without it the
    # vllm-builder stage fails to compile with
    # "fatal error: elfutils/libdwfl.h: No such file or directory".
    # Declared as an unversioned seed in the reviewed lockfile; bump.sh
    # resolves the exact version against the pinned apt snapshot. Match only
    # an active (non-commented) entry so a commented-out "# libdw-dev" line
    # does not satisfy the contract, and accept either the bare seed or the
    # version-pinned form bump.sh writes back.
    active = [
        line.strip()
        for line in read("locks/apt-packages.txt").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    assert any(
        re.fullmatch(r"libdw-dev(?:=.+)?", entry) for entry in active
    )


def main():
    tests = [
        test_flashinfer_index_is_an_explicit_build_input,
        test_lock_generation_and_runtime_use_the_same_indexes,
        test_quack_is_pinned_for_cutlass_dsl_compatibility,
        test_transformers_is_a_monitored_runtime_seed,
        test_b12x_is_no_longer_a_standalone_runtime_seed,
        test_vllm_audio_extra_is_a_runtime_seed,
        test_instanttensor_supports_vllm_copy_api,
        test_random_lock_paths_are_normalized,
        test_build_revision_comparison_uses_trusted_main_schema_roles,
        test_libdw_dev_is_present_for_deepgemm_build,
    ]
    for test in tests:
        test()
        print(f"PASS: {test.__name__}")
    print(f"All {len(tests)} package-index contract tests passed!")


if __name__ == "__main__":
    main()
