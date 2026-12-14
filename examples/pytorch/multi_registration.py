import mechiviz as mv
import fastplotlib as fpl
import torch

M, K, N = 64, 32, 64  # a is (M, K), b is (K, N), c is (M, N)


class DualNoiseModel:
    """Two parameters, no gradients, no loss. Just two things that change."""

    def __init__(self):
        self.a = torch.randn(M, K, device="cuda")
        self.b = torch.randn(K, N, device="cuda")
        self.step = 0

    def train_step(self):
        self.a.normal_()  # in-place refresh, stays on GPU
        self.b.normal_()
        self.step += 1


model = DualNoiseModel()

# c is managed by the user, outside the model (like an intermediate or activation):
# allocate it once, then write into it in place every step
c = torch.empty(M, N, device="cuda")
torch.matmul(model.a, model.b, out=c)

# ------------ plotting

figure = fpl.Figure(
    shape=(1, 3),
    size=(1200, 450),
    names=[f"a ({M} x {K})", f"b ({K} x {N})", f"c = a @ b ({M} x {N})"],
)
figure.canvas.set_title("MatMul Demo")
for subplot in figure:
    subplot.axes.visible = False
    subplot.tooltip.enabled = False

c_lim = 3 * K**0.5  # each entry of c is a sum of K products, std = sqrt(K)

a_graphic = figure[0, 0].add_image(
    model.a.cpu().numpy(), cmap="coolwarm", vmin=-3, vmax=3
)
b_graphic = figure[0, 1].add_image(
    model.b.cpu().numpy(), cmap="coolwarm", vmin=-3, vmax=3
)
c_graphic = figure[0, 2].add_image(
    c.cpu().numpy(), cmap="coolwarm", vmin=-c_lim, vmax=c_lim
)

# multi registration: tensors and graphics are zipped pairwise
# two model tensors and one user-managed tensor, all linked the same way
mv.register(
    [model.a, model.b, c],
    [a_graphic, b_graphic, c_graphic],
)

figure.show()


# ------------- update
def animate():
    if model.step > 300:
        return

    model.train_step()

    # the user's own computation, written into the registered tensor
    torch.matmul(model.a, model.b, out=c)

    # updates all three images: one sync, one submit
    mv.update()
    if model.step % 60 == 0:
        print(f"step {model.step}")


figure[0, 0].add_animations(animate)

if __name__ == "__main__":
    fpl.loop.run()
