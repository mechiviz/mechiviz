import atexit
import warnings
from dataclasses import dataclass
from typing import Callable

import torch
from fastplotlib.graphics import ImageGraphic, LineGraphic, ScatterGraphic

from .shared import TorchTensorBuffer, TorchTensorTexture

__all__ = ["Registry", "register", "update", "deregister"]


@dataclass
class _Entry:
    wrapper: TorchTensorBuffer | TorchTensorTexture
    tensor: torch.Tensor
    fn: Callable | None = None  # transform, None shows the tensor as is


class Registry:
    """Links from torch tensors to fastplotlib graphics, one link per graphic."""

    def __init__(self):
        self._entries: dict = {}

    def register(self, tensor: torch.Tensor, graphic):
        """Link ``tensor`` to ``graphic``'s data.

        As a plain call the tensor is shown as is. As a decorator, the decorated
        function is the transform: it gets the tensor and returns what to show.
        The function is returned unchanged.
        """
        _check_tensor(tensor)

        self.deregister(graphic)  # replace any old link
        entry = _Entry(_adopt(graphic), tensor)
        self._entries[graphic] = entry

        def set_transform(fn):
            entry.fn = fn
            return fn

        return set_transform

    def update(self, *graphics):
        """Group update: run transforms and copy the results into their graphics.

        No arguments: every registered graphic. With graphics: just those. All
        the writes share one CUDA sync, one command encoder and one queue submit.
        """
        explicit = len(graphics) > 0
        if not explicit:
            graphics = list(self._entries)  # a copy, transforms may (de)register

        # 1. torch side: run transforms and write into the shared buffers
        written = []
        with torch.no_grad():
            for graphic in graphics:
                entry = self._entries.get(graphic)
                if entry is None:
                    if explicit:
                        raise KeyError(f"{graphic} is not registered with mechiviz")
                    continue  # deregistered during this update

                if graphic.deleted:
                    self.deregister(graphic)
                    continue

                out = entry.tensor if entry.fn is None else entry.fn(entry.tensor)
                try:
                    entry.wrapper.write(torch.as_tensor(out))
                except ValueError as e:
                    fn = entry.fn.__name__ if entry.fn is not None else "no transform"
                    name = f" {graphic.name!r}" if graphic.name else ""
                    raise ValueError(
                        f"{e} ({fn} -> {type(graphic).__name__}{name})"
                    ) from e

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
        """Stop updating graphics and free their shared buffers. No arguments: all.

        Graphics keep their last frame, since mechiviz copies into their own buffers.
        """
        if not graphics:
            graphics = list(self._entries)

        for graphic in graphics:
            entry = self._entries.pop(graphic, None)
            if entry is not None:
                entry.wrapper.close()


def _check_tensor(tensor):
    """Warn about tensors that will never update, or that update through a slow path."""
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"expected a torch.Tensor, got {type(tensor).__name__}")

    # stacklevel=3 points the warnings at the user's register() call
    if tensor.grad_fn is not None and not tensor._is_view():
        warnings.warn(
            "this tensor looks like an activation from a single forward pass, so it "
            "will never change; register a persistent tensor and copy_() new "
            "activations into it each step",
            stacklevel=3,
        )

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
        # fill=0.0 keeps z at 0 when a transform returns 2D positions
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
