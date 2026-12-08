"""List idle devices through CUDA when NVML is unavailable."""

import ctypes as c
from pathlib import Path


cuda = c.CDLL("libcuda.so.1")


def check(status):
    if status:
        raise RuntimeError(f"CUDA driver error {status}")


check(cuda.cuInit(0))
count = c.c_int()
check(cuda.cuDeviceGetCount(c.byref(count)))
for index in range(count.value):
    device = c.c_int()
    context = c.c_void_p()
    bus = c.create_string_buffer(64)
    check(cuda.cuDeviceGet(c.byref(device), index))
    check(cuda.cuDeviceGetPCIBusId(bus, len(bus), device))
    fields = dict(line.split(":", 1) for line in (
        Path("/proc/driver/nvidia/gpus") / bus.value.decode().lower() / "information"
    ).read_text().splitlines() if ":" in line)
    if cuda.cuDevicePrimaryCtxRetain(c.byref(context), device):
        continue
    try:
        check(cuda.cuCtxSetCurrent(context))
        free, total = c.c_size_t(), c.c_size_t()
        check(cuda.cuMemGetInfo_v2(c.byref(free), c.byref(total)))
        if total.value - free.value < 640 * 2**20:
            print(index, fields["Device Minor"].strip(), fields["GPU UUID"].strip())
    finally:
        cuda.cuCtxSetCurrent(c.c_void_p())
        cuda.cuDevicePrimaryCtxRelease_v2(device)
