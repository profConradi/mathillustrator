# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo>=0.25.2", "numpy", "mathillustrator"]
#
# [tool.uv.sources]
# mathillustrator = { path = "..", editable = true }
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")

with app.setup:
    import marimo as mo
    import numpy as np

    import mathillustrator as mi


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # 23 · Diffusion-limited aggregation

    Random walkers wander in from far away and stick when they touch the cluster. The process is a
    generator (each `yield` is the next state); the animation advances it, and going back uses the states
    already reached. Colour follows the time of arrival.
    """)


@app.function
def dla(rng, walkers=300, size=401):
    """Diffusion-limited aggregation on a lattice; yields the cluster each time it grows."""
    c = size // 2
    grid = np.zeros((size, size), bool)
    grid[c, c] = True
    cluster, rmax = [0j], 1.0
    step = np.array([1, -1, 1j, -1j])

    def launch(k):
        a = rng.uniform(0, 2 * np.pi, k)
        return np.round((rmax + 4) * np.cos(a)) + 1j * np.round((rmax + 4) * np.sin(a))

    z = launch(walkers)
    while rmax < c - 6:
        z = z + step[rng.integers(0, 4, len(z))]
        far = np.abs(z) > min(2 * rmax + 12, c - 2)
        z[far] = launch(far.sum())
        i, j = (z.imag + c).astype(int), (z.real + c).astype(int)
        touch = grid[i + 1, j] | grid[i - 1, j] | grid[i, j + 1] | grid[i, j - 1]
        for k in np.flatnonzero(touch & ~grid[i, j]):
            if not grid[i[k], j[k]]:
                grid[i[k], j[k]] = True
                cluster.append(z[k])
                rmax = max(rmax, abs(z[k]))
                yield np.array(cluster)
        z[touch] = launch(touch.sum())


@app.cell
def _():
    # battery
    D = mi.sample(dla, steps=4000, on=mi.plane(-150, 150))
    mi.animate(D, "steps", (0, 6000), frames=40)


if __name__ == "__main__":
    app.run()
