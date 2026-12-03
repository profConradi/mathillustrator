import marimo

app = marimo.App()


@app.cell
def _():
    import mathillustrator as mi
    return (mi,)


@app.cell
def _(mi):
    r = mi.param(3.5, (2.5, 4.0))
    mi.atlas(mi.iterate(lambda x, r: r * x * (1 - x), r=r, on=mi.interval(0, 1)), mi.attractor, over="r")
    return


if __name__ == "__main__":
    app.run()
