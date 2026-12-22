# SPDX-License-Identifier: SUL-1.0
"""Turns a wish such as devices="all" into the devices of this computer."""

import ctypes
import os
import warnings

from falak_ml.forecast import _validation


def choose(devices: int | str, device: str | None) -> tuple[int | str, str]:
    """Checks a device count and looks for GPUs if several are wanted."""
    if not isinstance(devices, str) or devices != "all":
        try:
            devices = _validation.positive(devices, "devices")
        except ValueError as error:
            raise ValueError(
                f"devices accepts 'all' or a positive number, not {devices!r}"
            ) from error
    if device is None:
        device = "cpu" if devices == 1 else "auto"
    return devices, device


def gpus() -> int:
    """Counts the NVIDIA GPUs that this process may use, without PyTorch."""
    for name in ("libcuda.so.1", "nvcuda.dll"):
        try:
            driver = ctypes.CDLL(name)
        except OSError:
            continue
        found = ctypes.c_int()
        if not driver.cuInit(0) and not driver.cuDeviceGetCount(
            ctypes.byref(found)
        ):
            return found.value
    return 0


def names(device: str, devices: int | str, found: int) -> list[str]:
    """Lists the devices to use, one entry per process.

    Args:
        device: What the caller asked for, such as cpu, cuda or auto.
        devices: "all" or a number of devices.
        found: Number of usable NVIDIA GPUs.

    Returns:
        Names such as cuda:0, or cpu once per process without a GPU.
        One device is returned as cuda, cpu or the name given.

    Raises:
        ValueError: If this computer has fewer GPUs than requested.
    """
    if device == "cpu":
        return ["cpu"] * (1 if devices == "all" else devices)
    if device not in ("cuda", "auto"):
        return [device]
    if devices == 1:
        return ["cuda" if found or device == "cuda" else "cpu"]
    if devices == "all":
        if not found:
            warnings.warn(
                "devices='all' found no NVIDIA GPU. Using one device.",
                stacklevel=3,
            )
        devices = found
    return _numbered(devices, found)


def _numbered(devices: int, found: int) -> list[str]:
    """Names several GPUs, or the only device of this computer."""
    if devices > found:
        have = f"only {found}" if found else "none"
        raise ValueError(
            f"devices={devices} needs {devices} NVIDIA GPUs, but this "
            f"computer has {have}. Use devices='all' for what is there, or "
            f"add device='cpu' to use {devices} processes without a GPU."
        )
    if devices < 2:
        return ["cuda" if devices else "cpu"]
    return [f"cuda:{index}" for index in range(devices)]


def alone(name: str) -> dict[str, str]:
    """Returns the environment that shows a process only its own GPU."""
    if not name.startswith("cuda:"):
        return {}
    index = int(name.partition(":")[2])
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    # The parent counts within the GPUs that it can see itself.
    chosen = visible.split(",")[index].strip() if visible else str(index)
    return {"CUDA_VISIBLE_DEVICES": chosen}
