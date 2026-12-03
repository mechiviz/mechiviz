import mechiviz as mv
import fastplotlib as fpl
import wgpu
import torch

SIZE = 64
CHANNELS = 3


class NoiseModel:
    """One parameter, no gradients, no loss. Just something that changes."""

    def __init__(self, size: int = SIZE, channels: int = CHANNELS):
        self.state = torch.rand(size, size, channels, device="cuda")
        self.step = 0

    def train_step(self):
        # Smooth drift rather than pure noise
        self.state.add_(torch.randn_like(self.state) * 0.05).clamp_(0, 1)
        self.step += 1


model = NoiseModel()

# ------------ plotting

figure = fpl.Figure(size=(600, 600))
figure.canvas.set_title("Noise Demo")
figure[0, 0].axes.visible = False
figure[0, 0].tooltip.enabled = False

image_graphic = figure[0, 0].add_image(
    data=model.state.cpu().numpy(),
    vmin=0,
    vmax=1,
)

# register the tensor and graphic
# creates the shared buffer under the hood and links the
# model tensor to the graphic through the shared buffer
mv.register(model.state, image_graphic)


label = figure[0, 0].add_text(
    text=f"random {CHANNELS}-channel noise, torch -> shared wgpu memory",
    font_size=15,
    anchor="bottom-center",
    offset=(int(SIZE / 2), SIZE + 5, 0),
)

figure.show()


# ------------- update
def animate():
    if model.step > 300:
        return

    model.train_step()
    mv.update()
    if model.step % 60 == 0:
        print(f"step {model.step}")


figure[0, 0].add_animations(animate)

if __name__ == "__main__":
    fpl.loop.run()
