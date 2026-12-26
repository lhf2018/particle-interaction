"""在 import cupy 之前调用 register_nvidia_dlls()。

pip 装的 nvidia-*-cu11 轮子（NVRTC / cuRAND / cudart）把 DLL 放在 site-packages/nvidia/*/bin，
不在 PATH 上；不装完整 CUDA Toolkit 时 CuPy 会报 "nvrtc64_112_0.dll" / "curand" 找不到。
这里把这些目录注册进 DLL 搜索路径，并屏蔽 "CUDA path could not be detected" 警告。
"""

import glob
import os
import sys
import sysconfig
import warnings

_done = False


def register_nvidia_dlls() -> None:
    global _done
    if _done:
        return
    _done = True
    warnings.filterwarnings("ignore", message="CUDA path could not be detected")
    roots = {sys.prefix, sysconfig.get_paths().get("purelib", sys.prefix)}
    seen = set()
    for root in roots:
        for d in glob.glob(os.path.join(root, "**", "nvidia", "*", "bin"), recursive=True):
            d = os.path.normcase(os.path.abspath(d))
            if d in seen:
                continue
            seen.add(d)
            try:
                os.add_dll_directory(d)
            except (AttributeError, OSError):
                pass
            os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")


register_nvidia_dlls()
