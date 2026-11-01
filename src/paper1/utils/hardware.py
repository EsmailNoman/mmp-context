"""Hardware detection, device management, and reproducibility utilities."""

from __future__ import annotations

import os
import platform
import random
from typing import Dict, Optional

import numpy as np


def get_device(requested: str = "auto") -> str:
    """
    Resolve the device string.

    Parameters
    ----------
    requested:
        "auto": use CUDA if available, else CPU
        "cuda": require CUDA (raises if unavailable)
        "cpu": always CPU

    Returns
    -------
    Device string: "cuda" or "cpu"
    """
    try:
        import torch
        has_cuda = torch.cuda.is_available()
    except ImportError:
        has_cuda = False

    if requested == "auto":
        return "cuda" if has_cuda else "cpu"
    elif requested == "cuda":
        if not has_cuda:
            raise RuntimeError(
                "CUDA requested but not available. "
                "Set device: cpu in config or install CUDA."
            )
        return "cuda"
    elif requested == "cpu":
        return "cpu"
    else:
        raise ValueError(f"Unknown device: {requested!r}")


def set_seed(seed: int, deterministic: bool = True) -> None:
    """
    Set all random seeds for reproducibility.

    Parameters
    ----------
    seed:
        Integer seed value.
    deterministic:
        If True, enforce deterministic algorithms in PyTorch.
        May slow training slightly.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.use_deterministic_algorithms(True, warn_only=True)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def get_hardware_info() -> Dict[str, str]:
    """
    Collect hardware and software information for reproducibility records.

    Returns
    -------
    Dict with platform, Python version, PyTorch version, CUDA version, GPU name.
    """
    import sys
    info: Dict[str, str] = {
        "platform": platform.platform(),
        "python_version": sys.version,
        "numpy_version": np.__version__,
    }

    try:
        import torch
        info["torch_version"] = torch.__version__
        info["cuda_available"] = str(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["cuda_version"] = torch.version.cuda or "unknown"
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["gpu_count"] = str(torch.cuda.device_count())
    except ImportError:
        info["torch_version"] = "not installed"

    try:
        from rdkit import __version__ as rdkit_version
        info["rdkit_version"] = rdkit_version
    except ImportError:
        info["rdkit_version"] = "not installed"

    return info
