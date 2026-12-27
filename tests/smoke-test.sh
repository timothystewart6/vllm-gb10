#!/usr/bin/env bash
# tests/smoke-test.sh
#
# Post-build sanity check for the vllm-gb10 image on DGX Spark (GB10 / sm_121a).
# Runs inside the container - do not execute on the host directly.
#
# Usage from the workflow (image already loaded):
#   IMAGE="ghcr.io/timothystewart6/vllm-gb10:${VLLM_REF}-gb10.${GB10_BUILD}"
#   docker run --rm --gpus all \
#     -v "${GITHUB_WORKSPACE}/tests/smoke-test.sh:/tmp/smoke-test.sh:ro" \
#     "${IMAGE}" bash /tmp/smoke-test.sh
#
# Standalone (with the image tagged locally as vllm-node):
#   docker run --rm --gpus all \
#     -v "$(pwd)/tests/smoke-test.sh:/tmp/smoke-test.sh:ro" \
#     vllm-node bash /tmp/smoke-test.sh

set -euo pipefail

PASS=0
FAIL=0

pass() { echo "  PASS: $*"; PASS=$((PASS+1)); }
fail() { echo "  FAIL: $*" >&2; FAIL=$((FAIL+1)); }

echo "=== vllm-gb10 smoke test ==="
echo

# -----------------------------------------------------------------
# 1. Python imports
# -----------------------------------------------------------------
echo "[1/6] Python imports"
python3 - <<'PYEOF'
import sys, importlib

for pkg in ("torch", "vllm", "flashinfer", "b12x"):
    try:
        mod = importlib.import_module(pkg)
        print(f"  {pkg}: {getattr(mod, '__version__', '(no __version__)')}")
    except ImportError as e:
        print(f"  MISSING: {pkg} - {e}", file=sys.stderr)
        sys.exit(1)
PYEOF
pass "torch / vllm / flashinfer / b12x all importable"

# -----------------------------------------------------------------
# 2. CUDA availability: init, allocation, and a real matmul
#
# Runs ahead of every GPU-dependent backend check so a host/driver/
# container-runtime failure is reported here instead of surfacing later
# as an opaque backend error (the v0.35.0 verify failure reported
# "No CUDA GPUs are available" from inside the B12X capability probe
# while the host GPU required a reset).
# -----------------------------------------------------------------
echo
echo "[2/6] CUDA availability"
python3 - <<'PYEOF'
import sys, torch

if not torch.cuda.is_available():
    print("  CUDA not available", file=sys.stderr)
    sys.exit(1)

n = torch.cuda.device_count()
for i in range(n):
    name = torch.cuda.get_device_name(i)
    cap  = torch.cuda.get_device_capability(i)
    print(f"  gpu{i}: {name}  capability={cap[0]}.{cap[1]}")
    if cap[0] != 12:
        print(f"  WARNING: expected compute capability 12.x (GB10/sm_121a), got {cap[0]}.{cap[1]}")

# Prove the device can actually initialize and run work, not merely
# enumerate. A host GPU stuck in an error state can still report
# is_available()=True and device_count()=1 while cuda init fails.
torch.cuda.init()
tensor = torch.ones((256, 256), device="cuda", dtype=torch.bfloat16)
product = tensor @ tensor
torch.cuda.synchronize()
assert product.shape == (256, 256), "GPU matmul returned an unexpected shape"
assert torch.all(product == 256.0), "GPU matmul produced wrong values"
print("  cuda init, allocation, and matmul succeeded")
PYEOF
pass "CUDA visible and GPU compute works"

# -----------------------------------------------------------------
# 3. B12X capability: FlashInfer-owned namespace, no silent fallback
# -----------------------------------------------------------------
echo
echo "[3/6] B12X capability"
python3 - <<'PYEOF'
import importlib
import importlib.metadata
from pathlib import Path

import torch

from vllm.config import KernelConfig, VllmConfig, set_current_vllm_config
# vLLM 0.36.0 renamed this kernel (upstream PR #68505 dropped the ScaledMM
# names); the class and its contract are otherwise unchanged.
from vllm.model_executor.kernels.linear import (
    B12xTensorFp8LinearKernel,
    init_fp8_linear_kernel,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8StaticTensorSym,
)
from vllm.utils import b12x as vllm_b12x

try:
    standalone = importlib.metadata.version("b12x")
except importlib.metadata.PackageNotFoundError:
    pass
else:
    raise SystemExit(f"  standalone b12x distribution still installed: {standalone}")

assert vllm_b12x.has_b12x(), "vLLM cannot find the B12X namespace"
b12x = importlib.import_module("b12x")
flashinfer = importlib.metadata.distribution("flashinfer-python")
origin = Path(b12x.__file__).resolve()
assert any(
    flashinfer.locate_file(path).resolve() == origin
    for path in flashinfer.files or ()
    if path.name == origin.name
), f"FlashInfer does not own the imported B12X implementation at {origin}"

for dependency in ("cutlass.cute", "rich", "safetensors"):
    importlib.import_module(dependency)
for accessor in (
    vllm_b12x.get_b12x_blockscaled,
    vllm_b12x.get_b12x_intrinsics,
    vllm_b12x.get_b12x_mxfp8_linear,
    vllm_b12x.get_b12x_tensor_fp8_linear,
    vllm_b12x.get_b12x_fused_moe,
    vllm_b12x.get_b12x_paged_attention,
):
    assert accessor() is not None, f"vLLM could not load {accessor.__name__}()"

print(f"  b12x namespace provided by flashinfer: {origin}")

# Use vLLM's static tensor-FP8 dispatch and FlashInfer's 7x128 by 128x64
# reference case. Exercise the same packed-weight warmup path as serving.
config = VllmConfig(kernel_config=KernelConfig(linear_backend="b12x"))
with torch.inference_mode(), set_current_vllm_config(config):
    kernel = init_fp8_linear_kernel(
        activation_quant_key=kFp8StaticTensorSym,
        weight_quant_key=kFp8StaticTensorSym,
        input_dtype=torch.bfloat16,
        out_dtype=torch.bfloat16,
        weight_shape=(64, 128),
    )
    assert isinstance(kernel, B12xTensorFp8LinearKernel), (
        f"B12X requested but vLLM selected {type(kernel).__name__}"
    )
    torch.manual_seed(20260729)
    source = torch.randn((7, 128), device="cuda", dtype=torch.bfloat16)
    source = source.clamp(-4, 4).to(torch.float8_e4m3fn)
    weight = torch.randn((128, 64), device="cuda", dtype=torch.bfloat16)
    weight = weight.clamp(-4, 4).to(torch.float8_e4m3fn)
    scale = torch.tensor(0.0002, dtype=torch.float32, device="cuda")
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(weight, requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(scale, requires_grad=False)
    layer.input_scale = torch.nn.Parameter(torch.ones_like(scale), requires_grad=False)
    kernel.process_weights_after_loading(layer)
    kernel.get_b12x_warmup_unit(layer, (7,), torch.bfloat16).compile()
    actual = kernel.apply_weights(layer, source.to(torch.bfloat16))
    expected = (source.float() @ weight.float()) * scale
    torch.testing.assert_close(actual, expected.to(torch.bfloat16), rtol=1e-2, atol=2e-3)
    print(f"  {type(kernel).__name__}: warmup and CUDA output match the FP8 reference")
PYEOF
pass "FlashInfer owns B12X and vLLM executes the selected B12X FP8 kernel"

# -----------------------------------------------------------------
# 4. NCCL symlink points at the Spark-aware library
# -----------------------------------------------------------------
echo
echo "[4/6] NCCL symlink"
python3 - <<'PYEOF'
import os, sys

LINK = "/usr/local/lib/python3.12/dist-packages/nvidia/nccl/lib/libnccl.so.2"
if not os.path.lexists(LINK):
    print(f"  symlink missing: {LINK}", file=sys.stderr)
    sys.exit(1)

target = os.readlink(LINK)
real   = os.path.realpath(LINK)
print(f"  {LINK}")
print(f"    -> {target}")
print(f"  realpath: {real}")

if not os.path.exists(real):
    print(f"  symlink target does not exist: {real}", file=sys.stderr)
    sys.exit(1)

# Must point somewhere under /usr/lib (our Spark-aware NCCL), not the
# wheel-bundled copy under dist-packages/nvidia/nccl/lib/.
if "dist-packages/nvidia/nccl" in real:
    print(f"  WARN: symlink still resolves inside wheel bundle ({real}); "
          "custom NCCL may not be active", file=sys.stderr)
    sys.exit(1)
PYEOF
pass "NCCL symlink targets Spark-aware library"

# -----------------------------------------------------------------
# 5. Build artifacts present inside the image
# -----------------------------------------------------------------
echo
echo "[5/6] Build artifacts"
for f in \
    /workspace/build-artifacts/wheel-sha256.txt \
    /workspace/build-artifacts/nccl-sha256.txt \
    /workspace/build-metadata.yaml; do
    if [[ ! -f "$f" ]]; then
        fail "missing $f"
    else
        pass "$f present"
    fi
done

echo
echo "  -- wheel-sha256.txt --"
cat /workspace/build-artifacts/wheel-sha256.txt

echo
echo "  -- build-metadata.yaml (first 8 lines) --"
head -8 /workspace/build-metadata.yaml

# -----------------------------------------------------------------
# 6. vllm --version sanity
# -----------------------------------------------------------------
echo
echo "[6/6] vllm --version"
python3 -m vllm.scripts --help > /dev/null 2>&1 || true
python3 -c "import vllm; print('  vllm:', vllm.__version__)"
pass "vllm module loads cleanly"

# -----------------------------------------------------------------
# Summary
# -----------------------------------------------------------------
echo
echo "=== smoke test summary: ${PASS} passed, ${FAIL} failed ==="
if [[ "${FAIL}" -gt 0 ]]; then
    exit 1
fi
