import marimo

app = marimo.App()


@app.cell
def _():
    import mathillustrator as mi
    import numpy as np
    return mi, np


@app.cell
def _(mi, np):
    # the parameter is defined in the cell that displays it: marimo does not re-run this cell
    roots = mi.points([1, -0.5 + 0.8j, -0.5 - 0.8j, 0.4j])

    def newton(z, roots):
        p = np.poly(roots)
        return z - np.polyval(p, z) / np.polyval(np.polyder(p), z)

    mi.iterate(newton, roots=roots, on=mi.plane(-2, 2))
    return


if __name__ == "__main__":
    app.run()
