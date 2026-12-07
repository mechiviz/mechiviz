import atexit
import warnings
from dataclasses import dataclass

import torch
from fastplotlib.graphics import ImageGraphic, LineGraphic, ScatterGraphic

from .shared import TorchTensorBuffer, TorchTensorTexture

__all__ = ["Registry", "register", "update", "deregister"]


@dataclass
class _Entry:
    wrapper: TorchTensorBuffer | TorchTensorTexture
    tensor: torch.Tensor


class Registry:
    """Links from torch tensors to fastplotlib graphics, one link per graphic."""

    def __init__(self):
        self._entries: dict = {}

    def register(self, tensors, graphics):
        """Link tensors to graphics' data; each tensor is shown as is.

        One tensor and one graphic, or a list/tuple of each of the same length,
        linked pairwise. Every pair is checked before any is registered, so a bad
        pair registers nothing.
        """
        if not isinstance(tensors, (list, tuple)):
            tensors = [tensors]
        if not isinstance(graphics, (list, tuple)):
            graphics = [graphics]
        if len(tensors) != len(graphics):
            raise ValueError(f"got {len(tensors)} tensors but {len(graphics)} graphics")

        # check every pair first; each wrapper allocates a shared buffer
        new = []
        try:
            for tensor, graphic in zip(tensors, graphics):
                _check_tensor(tensor)
                wrapper = _adopt(graphic)
                new.append((graphic, _Entry(wrapper, tensor)))
                wrapper._src_channels(tensor)  # same shape checks as every write
        except Exception:
            for _, entry in new:
                entry.wrapper.close()
            raise

        for graphic, entry in new:
            self.deregister(graphic)  # replace any old link
            self._entries[graphic] = entry

    def update(self, *graphics):
        """Group update: copy each registered tensor into its graphic.

        No arguments: every registered graphic. With graphics: just those. All
        the writes share one CUDA sync, one command encoder and one queue submit.
        """
        explicit = len(graphics) > 0
        if not explicit:
            graphics = list(self._entries)

        # 1. torch side: write into the shared buffers
        written = []
        with torch.no_grad():
            for graphic in graphics:
                entry = self._entries.get(graphic)
                if entry is None:
                    if explicit:
                        raise KeyError(f"{graphic} is not registered with mechiviz")
                    continue

                if graphic.deleted:
                    self.deregister(graphic)
                    continue

                entry.wrapper.write(entry.tensor)
                written.append(entry)

        if not written:
            return

        # 2. one sync: every write above was queued on the current stream
        torch.cuda.current_stream().synchronize()

        # 3. wgpu side: one encoder and one submit for the whole group
        device = written[0].wrapper.device
        encoder = device.create_command_encoder()
        for entry in written:
            entry.wrapper.encode(encoder)
        device.queue.submit([encoder.finish()])

    def deregister(self, *graphics):
        """Stop updating graphics and free their shared buffers. No arguments: all."""
        if not graphics:
            graphics = list(self._entries)

        for graphic in graphics:
            entry = self._entries.pop(graphic, None)
            if entry is not None:
                entry.wrapper.close()


def _check_tensor(tensor):
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"expected a torch.Tensor, got {type(tensor).__name__}")

    if tensor.device != torch.device("cuda", torch.cuda.current_device()):
        warnings.warn(
            f"tensor is on {tensor.device}, not the GPU mechiviz shares memory with; "
            "updates still work but go through an extra copy",
            stacklevel=3,
        )


def _adopt(graphic):
    """Make a wrapper that writes into ``graphic``'s own data buffer."""
    if isinstance(graphic, ImageGraphic):
        textures = graphic.data.buffer
        if textures.size != 1:
            raise NotImplementedError(
                "tiled images (larger than the GPU's max texture size) aren't "
                "supported yet"
            )
        return TorchTensorTexture(textures.flat[0])

    if isinstance(graphic, (LineGraphic, ScatterGraphic)):
        # fill=0.0 keeps z at 0 when the tensor holds 2D positions
        return TorchTensorBuffer(graphic.data._fpl_buffer, fill=0.0)

    raise TypeError(
        f"can't link a {type(graphic).__name__}; supported: ImageGraphic, "
        "LineGraphic, ScatterGraphic"
    )


_default = Registry()
register = _default.register
update = _default.update
deregister = _default.deregister

# close shared buffers before Python tears down CUDA and wgpu in arbitrary order
atexit.register(_default.deregister)
