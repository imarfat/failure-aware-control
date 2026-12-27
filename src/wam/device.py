"""Probe the active PyTorch runtime, including a real tensor operation."""
import argparse
import json

import torch


def probe(require_cuda=False):
    available = torch.cuda.is_available()
    if require_cuda and not available:
        raise RuntimeError(f"CUDA required, unavailable in PyTorch {torch.__version__}")
    device = torch.device("cuda" if available else "cpu")
    check = torch.arange(4, device=device, dtype=torch.float32)
    if torch.dot(check, check).item() != 14:
        raise RuntimeError("Device tensor check failed")
    return dict(torch=str(torch.__version__), cuda_build=torch.version.cuda,
                cuda_available=available, devices=torch.cuda.device_count(),
                device=str(device), gpu=torch.cuda.get_device_name(0) if available else None,
                tensor_check="passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-cuda", action="store_true")
    print(json.dumps(probe(parser.parse_args().require_cuda), indent=2))
