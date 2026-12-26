"""Optional smoke test for the CUDA image.

The CPU image has no CUDA build of PyTorch, so this module is skipped there.
The GPU image runs it when started with ``docker run --gpus all``.
"""

import pytest
import torch


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires a CUDA-enabled torch build and an NVIDIA GPU"
)


def test_cuda_tensor_operation_on_gpu():
    assert torch.version.cuda is not None
    assert torch.cuda.device_count() >= 1
    assert torch.cuda.get_device_name(0)

    values = torch.arange(9, dtype=torch.float32, device="cuda").reshape(3, 3)
    gpu_result = (values @ values).cpu()
    cpu_result = values.cpu() @ values.cpu()

    torch.cuda.synchronize()
    assert torch.allclose(gpu_result, cpu_result, atol=1e-5)
