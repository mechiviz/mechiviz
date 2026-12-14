import os
from pathlib import Path

# until changes are integrated upstream, use vendored .so for wgpu-native
_SO = Path(__file__).parent / "_native_lib" / "libwgpu_native.so"
os.environ.setdefault("WGPU_LIB_PATH", str(_SO))

from .shared import TorchTensorTexture, TinygradTensorTexture, TorchTensorBuffer
from .registry import Registry, register, update, deregister
from .device import install
from .utils import style_config

__version__ = "0.0.1"

__all__ = [
    "Registry",
    "register",
    "update",
    "deregister",
    "TinygradTensorTexture",
    "TorchTensorTexture",
    "TorchTensorBuffer",
    "__version__",
    "install",
    "style_config",
]
