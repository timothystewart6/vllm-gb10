#!/usr/bin/env python3
"""Contract tests for the post-build smoke test (tests/smoke-test.sh).

The smoke test is the first GPU consumer in the verify job. Its check order
matters: basic CUDA init/allocation must run before GPU-dependent backend
checks so a host/driver failure is reported as an infrastructure failure
instead of surfacing as an opaque backend error (the v0.35.0 verify failure
reported "No CUDA GPUs are available" from inside the B12X capability probe
while the host GPU required a reset).
"""

import re
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
SMOKE_TEST = ROOT / "tests" / "smoke-test.sh"


def read():
    return SMOKE_TEST.read_text(encoding="utf-8")


def test_smoke_test_exists_and_parses():
    assert SMOKE_TEST.is_file(), "missing tests/smoke-test.sh"
    result = subprocess.run(
        ["bash", "-n", str(SMOKE_TEST)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, f"bash -n failed: {result.stderr}"


def test_all_six_sections_present_and_ordered():
    content = read()
    headers = re.findall(r'echo "\[(\d)/6\] (.+)"', content)
    numbers = [int(number) for number, _ in headers]
    assert numbers == [1, 2, 3, 4, 5, 6], f"unexpected section order: {headers}"
    titles = dict(zip(numbers, (title for _, title in headers)))
    assert titles[1] == "Python imports"
    assert "CUDA availability" in titles[2]
    assert "B12X capability" in titles[3]


def test_cuda_init_and_allocation_run_before_b12x_checks():
    content = read()
    cuda_at = content.index("[2/6] CUDA availability")
    b12x_at = content.index("[3/6] B12X capability")
    assert cuda_at < b12x_at, "CUDA availability must run before B12X capability"
    cuda_section = content[cuda_at:b12x_at]
    # The CUDA section must prove the device can initialize, allocate, and
    # compute, not merely enumerate devices: a GPU stuck in an error state
    # can still report is_available()=True while cuda init fails.
    assert "torch.cuda.init()" in cuda_section
    assert 'device="cuda"' in cuda_section
    assert "torch.cuda.synchronize()" in cuda_section
    assert "matmul" in cuda_section


def test_b12x_section_still_executes_kernel_and_checks_numerics():
    content = read()
    b12x_section = content[content.index("[3/6] B12X capability"):]
    # The B12X capability check must keep the real kernel dispatch, the
    # FlashInfer ownership assertion, and the numerical reference compare.
    # Reordering the CUDA probe must never weaken these guarantees.
    assert "init_fp8_linear_kernel(" in b12x_section
    assert "B12xTensorFP8ScaledMMLinearKernel" in b12x_section
    assert "linear_backend=\"b12x\"" in b12x_section
    assert "torch.testing.assert_close(" in b12x_section
    assert "standalone b12x distribution still installed" in b12x_section


def main():
    tests = [
        test_smoke_test_exists_and_parses,
        test_all_six_sections_present_and_ordered,
        test_cuda_init_and_allocation_run_before_b12x_checks,
        test_b12x_section_still_executes_kernel_and_checks_numerics,
    ]
    for test in tests:
        test()
        print(f"PASS: {test.__name__}")
    print(f"All {len(tests)} smoke test contract tests passed!")


if __name__ == "__main__":
    main()
