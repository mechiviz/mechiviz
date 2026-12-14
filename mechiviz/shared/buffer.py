import wgpu
import pygfx as gfx
from pygfx.renderers.wgpu.engine.update import ensure_wgpu_object, update_resource

from ..device import SharedTensorBuffer

DEFAULT_USAGE = (
    wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.VERTEX | wgpu.BufferUsage.STORAGE
)


class _TensorBufferBase:
    def __init__(self, buffer: gfx.Buffer, usage: int = DEFAULT_USAGE):
        if not isinstance(buffer, gfx.Buffer):
            raise TypeError(f"expected gfx.Buffer, got {type(buffer).__name__}")

        self.buffer = buffer
        self.usage = usage
        self._wgpu_buffer = self._resolve()
        self.nitems, self.n_channels = self._buffer_shape(buffer)

        self.fmt = str(buffer.format)
        self.nbytes = buffer.nbytes

        self._alloc()

    def _alloc(self) -> None:
        raise NotImplementedError

    @property
    def format(self) -> str:
        return self.fmt

    @staticmethod
    def _buffer_shape(buf) -> tuple[int, int]:
        data = getattr(buf, "data", None)
        if data is not None and getattr(data, "ndim", 0) == 2:
            return int(data.shape[0]), int(data.shape[1])
        fmt = str(buf.format)
        c = int(fmt.split("x")[0]) if "x" in fmt else 1
        return int(buf.nitems), c

    def _resolve(self):
        """Create the wgpu buffer with our usage flags and flush pending uploads."""
        if self.buffer._wgpu_object is None:
            # not created yet: pygfx creates it with these flags too
            self.buffer._wgpu_usage |= self.usage
        elif (self.buffer._wgpu_usage & self.usage) != self.usage:
            raise RuntimeError(
                "this buffer already exists on the GPU without the usage flags "
                "mechiviz writes need"
            )

        raw = ensure_wgpu_object(self.buffer)
        update_resource(self.buffer)
        return raw

    def _check_shape(self, shape) -> None:
        """Ensure shape of tensor being updated matches expected shape."""
        if tuple(shape) != (self.nitems,):
            raise ValueError(
                f"this buffer has {self.nitems} items, got a tensor with {shape[0]}."
            )

    def _src_channels(self, src) -> int:
        """Validate an update source and return how many channels it carries."""
        shape = tuple(src.shape)
        if len(shape) == 1:
            c = 1
        elif len(shape) == 2:
            c = shape[1]
        else:
            raise ValueError(f"expected (N,) or (N, C), got shape {shape}")

        self._check_shape(shape[:1])
        if c > self.n_channels:
            raise ValueError(
                f"source has {c} channels but buffer format {self.fmt} "
                f"stores {self.n_channels}."
            )
        return c


class TorchTensorBuffer(_TensorBufferBase):
    """torch backend: CUDA/Vulkan shared buffer + GPU-side copy into the buffer."""

    def __init__(
        self,
        buffer: gfx.Buffer,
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
        super().__init__(buffer, usage)

    def _alloc(self) -> None:
        """Allocate the shared buffer for the buffer's shape."""
        self.buf = SharedTensorBuffer(self.device, (self.nitems, self.n_channels))
        self.view = self.buf.view
        self.view.fill_(self.fill)

    def write(self, src) -> None:
        """Torch side: copy ``src`` into the shared buffer (cast + contiguity + D2D)."""
        c = self._src_channels(src)
        if src.ndim == 1:
            src = src[:, None]
        self.view[:, :c].copy_(src)

    def encode(self, encoder) -> None:
        """wgpu side: record the copy from the shared buffer into the buffer."""
        encoder.copy_buffer_to_buffer(
            self.buf.gpu_buffer, 0, self._wgpu_buffer, 0, self.nbytes
        )

    def update(self, src, synchronize: bool = True) -> None:
        """Write ``src`` and copy it into the buffer with its own submit."""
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
