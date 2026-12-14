import wgpu
import pygfx as gfx
from pygfx.renderers.wgpu.engine.update import ensure_wgpu_object, update_resource
from tinygrad import Tensor

from ..utils import padded_row_texels, copy_tensor_to_texture, bytes_per_texel
from ..device import SharedTensorBuffer, DEFAULT_NAME, SharedWebGpuDevice, installed

DEFAULT_USAGE = wgpu.TextureUsage.COPY_DST | wgpu.TextureUsage.TEXTURE_BINDING

_CHANNELS = {
    "r32float": 1,
    "r8unorm": 1,
    "rg32float": 2,
    "rgba32float": 4,
    "rgba8unorm": 4,
    "rgba8uint": 4,
}


class _TensorTextureBase:
    def __init__(self, texture: gfx.Texture, usage: int = DEFAULT_USAGE):
        if not isinstance(texture, gfx.Texture):
            raise TypeError(f"expected gfx.Texture, got {type(texture).__name__}")

        self.texture = texture
        self.usage = usage
        self._wgpu_texture = self._resolve()
        self.width, self.height = self._wgpu_texture.size[:2]

        fmt = str(self._wgpu_texture.format)
        if fmt not in _CHANNELS:
            raise ValueError(
                f"unsupported texture format {fmt!r}; "
                f"this class handles {sorted(_CHANNELS)}"
            )
        self.fmt = fmt
        self.bytes_per_texel = bytes_per_texel(fmt)
        self.n_channels = _CHANNELS[fmt]
        self.row_texels = padded_row_texels(self.width, fmt)
        self.padded = self.row_texels != self.width

        self._alloc()  # backend-specific

    def _alloc(self) -> None:
        raise NotImplementedError

    @property
    def format(self) -> str:
        return self.fmt

    def _resolve(self):
        """Create the wgpu texture with our usage flags and flush pending uploads."""
        if self.texture._wgpu_object is None:
            # not created yet: pygfx creates it with these flags too
            self.texture._wgpu_usage |= self.usage
        elif (self.texture._wgpu_usage & self.usage) != self.usage:
            raise RuntimeError(
                "this texture already exists on the GPU without the usage flags "
                "mechiviz writes need"
            )

        raw = ensure_wgpu_object(self.texture)
        update_resource(self.texture)
        return raw

    def _check_shape(self, shape) -> None:
        """Ensure shape of tensor being updated matches expected shape."""
        if tuple(shape) != (self.height, self.width):
            raise ValueError(
                f"this texture is {self.height}x{self.width}, got a tensor of "
                f"shape {tuple(shape)}."
            )

    def _src_channels(self, src) -> int:
        """Validate an update source and return how many channels it carries."""
        shape = tuple(src.shape)
        if len(shape) == 2:
            c = 1
        elif len(shape) == 3:
            c = shape[2]
        else:
            raise ValueError(f"expected (H, W) or (H, W, C), got shape {shape}")

        self._check_shape(shape[:2])
        if c > self.n_channels:
            raise ValueError(
                f"source has {c} channels but texture format {self.fmt} "
                f"stores {self.n_channels}."
            )
        return c


class TinygradTensorTexture(_TensorTextureBase):
    """tinygrad backend: true zero-copy via the shared wgpu device."""

    def __init__(
        self,
        texture: gfx.Texture,
        dev: "SharedWebGpuDevice | None" = None,
        device_name: str = DEFAULT_NAME,
        usage: int = DEFAULT_USAGE,
    ):
        if dev is None:
            dev = installed(device_name)
            if dev is None:
                raise RuntimeError(
                    "no shared device installed. Call mechiviz.gpu.install() "
                    "(after creating your renderer, before creating tensors) first."
                )
        self.dev = dev
        self._staging = None
        super().__init__(texture, usage)

    def _alloc(self) -> None:
        # staging is allocated lazily on the first padded update
        self._staging = None

    def update(self, t, synchronize: bool = True) -> None:
        c = self._src_channels(t)
        if c != self.n_channels:
            raise NotImplementedError(
                f"tinygrad backend currently handles {self.n_channels}-channel "
                f"data for format {self.fmt}; got {c} channels."
            )
        if self.fmt.endswith("float") and t.dtype.name != "float":
            t = t.float()
        src = self._write_staging(t) if self.padded else t.contiguous().realize()
        copy_tensor_to_texture(
            self.dev,
            src,
            self._wgpu_texture,
            width=self.width,
            height=self.height,
            fmt=self.fmt,
            synchronize=synchronize,
        )

    def _write_staging(self, t):
        if self._staging is None:
            self._staging = (
                Tensor.zeros(self.height, self.row_texels, device=self.dev.device)
                .contiguous()
                .realize()
            )
        self._staging[:, : self.width] = t
        return self._staging.contiguous().realize()


class TorchTensorTexture(_TensorTextureBase):
    """torch backend: CUDA/Vulkan shared buffer + GPU-side copy into the texture."""

    def __init__(
        self,
        texture: gfx.Texture,
        device=None,
        usage: int = DEFAULT_USAGE,
        fill: float = 1.0,
    ):
        if device is None:
            device = gfx.renderers.wgpu.get_shared().device  # pygfx's wgpu device
        self.device = device
        self.fill = fill
        self.buf = None
        self.view = None
        super().__init__(texture, usage)

    def _alloc(self) -> None:
        """Allocate the shared buffer for the texture's format."""
        if not self.fmt.endswith("32float"):
            raise TypeError(
                f"torch writes float32, but this texture is {self.fmt}; "
                "create the graphic from float32 data"
            )

        # flat scalars: one row is row_texels * n_channels float32 values
        self.buf = SharedTensorBuffer(
            self.device, (self.height, self.row_texels * self.n_channels)
        )
        # channel-shaped view over the same memory
        self.view = self.buf.view.view(self.height, self.row_texels, self.n_channels)
        # Fill once, not per frame: any channel the source doesn't carry (alpha,
        # typically) keeps this value for the buffer's lifetime.
        self.view.fill_(self.fill)

    def write(self, src) -> None:
        """Torch side: copy ``src`` into the shared buffer (cast + contiguity + D2D)."""
        c = self._src_channels(src)
        if src.ndim == 2:
            src = src[..., None]
        self.view[:, : self.width, :c].copy_(src)

    def encode(self, encoder) -> None:
        """wgpu side: record the copy from the shared buffer into the texture."""
        encoder.copy_buffer_to_texture(
            {
                "buffer": self.buf.gpu_buffer,
                "offset": 0,
                "bytes_per_row": self.bytes_per_texel * self.row_texels,
                "rows_per_image": self.height,
            },
            {"texture": self._wgpu_texture, "mip_level": 0, "origin": (0, 0, 0)},
            (self.width, self.height, 1),
        )

    def update(self, src, synchronize: bool = True) -> None:
        """Write ``src`` and copy it into the texture with its own submit."""
        self.write(src)
        self.buf._event.record()
        if synchronize:
            self.buf.sync()  # v1 coarse sync: CUDA done before the copy reads

        encoder = self.device.create_command_encoder()
        self.encode(encoder)
        self.device.queue.submit([encoder.finish()])

    def close(self):
        if self.buf is not None:
            self.buf.close()
            self.buf = None
            self.view = None
