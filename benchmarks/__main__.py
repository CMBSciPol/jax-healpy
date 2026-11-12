"""The benchmarks of jax-healpy, run with ``python -m benchmarks <group> <command>``.

    python -m benchmarks pixelfunc run jax-healpy
    python -m benchmarks sphtfunc run --nside 64 256 --methods healpy jax ducc0

Each group has a ``run`` command, which writes its results to ``benchmarks/results/``, and a
``chart`` command, which draws them.
"""

from cyclopts import App

from . import pixelfunc, sphtfunc

app = App(help='The benchmarks of jax-healpy.')
app.command(pixelfunc.app)
app.command(sphtfunc.app)

if __name__ == '__main__':
    app()
