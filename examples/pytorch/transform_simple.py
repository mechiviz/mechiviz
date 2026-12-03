import mechiviz as mv

import numpy as np
import fastplotlib as fpl

import torch
import torch.nn.functional as F

field = torch.randn(256, 256, device="cuda")

fig = fpl.Figure(size=(600, 600))
img = fig[0, 0].add_image(np.zeros((256, 256), dtype=np.float32), vmin=0, vmax=1)


@mv.register(field, img)
def smooth(f):
    f = F.avg_pool2d(f[None, None], 15, stride=1, padding=7)[0, 0]
    return (f - f.min()) / (f.max() - f.min())


def animate():
    field.add_(0.2 * torch.randn_like(field))
    mv.update()


fig[0, 0].add_animations(animate)
fig.show()

if __name__ == "__main__":
    fpl.loop.run()
