"""Benchmark of the pixel functions.

Each run times the functions of one library, healpy or jax-healpy, on the default device of JAX,
and writes the results to a YAML file in ``benchmarks/results/``:

    python -m benchmarks pixelfunc run healpy
    python -m benchmarks pixelfunc run jax-healpy --precision 32

The two libraries are timed in separate processes, so that the threads of JAX do not compete with
those of healpy. The chart command draws, for each number of points, the times of all the runs
relative to the fastest one:

    python -m benchmarks pixelfunc chart
"""

import timeit
from collections.abc import Callable
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from pprint import pprint
from typing import Any, Literal

import healpy as hp
import jax
import numpy as np
import pandas as pd
import yaml
from cyclopts import App
from jaxtyping import ArrayLike
from matplotlib.figure import Figure
from matplotlib.ticker import ScalarFormatter

from ._common import RESULTS_PATH, cpu_name, export_charts, slugify

BENCHMARKED_FUNCS = [
    'ang2vec',
    'vec2ang',
    'ang2pix',
    'pix2ang',
    'vec2pix',
    'pix2vec',
    'ring2nest',
    'nest2ring',
    'pix2xyf',
    'xyf2pix',
    'reorder',
    'get_interp_weights',
    'get_interp_val',
]
CHART_PATH_NAME = 'chart-{style}-n{n}.png'

LibraryType = Literal['healpy', 'jax-healpy']
PrecisionType = Literal['32', '64']

app = App(name='pixelfunc', help='Benchmark of the pixel functions.')


@dataclass(frozen=True)
class BenchmarkResult:
    library: str
    version: str
    processor: str
    processor_type: str
    precision: int
    n: int
    execution_times_s: dict[str, float]


@app.command
def run(
    library: LibraryType,
    nside: int = 512,
    n: int = 10_000_000,
    precision: PrecisionType = '64',
) -> None:
    """Time the pixel functions of a library and write the results to ``benchmarks/results/``.

    Parameters
    ----------
    library
        The library whose functions are timed.
    nside
        The resolution of the pixelization.
    n
        The number of points given to each function.
    precision
        The precision of the floating-point inputs, in bits.
    """
    if library == 'jax-healpy':
        version = f'jax({jax.__version__})'
        device = jax.devices()[0]
        processor = device.device_kind
        if processor == 'cpu':
            processor = cpu_name()
            processor_type = 'cpu'
        else:
            processor_type = 'gpu'
    elif library == 'healpy':
        version = hp.__version__
        processor = cpu_name()
        processor_type = 'cpu'
    else:
        raise ValueError(f'Invalid library {library}')

    rng = np.random.default_rng(0)
    execution_times = {}

    print(f'Running {library}...')
    for func_name in BENCHMARKED_FUNCS:
        execution_time = bench_it(library, func_name, nside, n, precision, rng)
        execution_times[func_name] = execution_time

    result = BenchmarkResult(
        library=library,
        version=version,
        processor=processor,
        processor_type=processor_type,
        precision=int(precision),
        n=n,
        execution_times_s=execution_times,
    )
    pprint(result)

    processor = processor.lower().replace('(c)', '').replace('(r)', '').replace('(tm)', '')
    path = RESULTS_PATH / f'{slugify(f"pixelfunc-{library}-{processor}-precision{precision}-n{n}")}.yaml'
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        yaml.dump(asdict(result), f)
    print(f'Results written in {path}')


@app.command
def chart(*, output_dir: Path = RESULTS_PATH) -> None:
    """Draw the results of ``benchmarks/results/``, one chart per number of points, in light and dark styles.

    The times of each function are relative to those of the fastest run.

    Parameters
    ----------
    output_dir
        The directory of the charts.
    """
    files = RESULTS_PATH.glob('pixelfunc-*.yaml')
    ns = {}
    for file in files:
        result_as_dict = yaml.safe_load(file.read_text())
        result = BenchmarkResult(**result_as_dict)
        ns.setdefault(result.n, []).append(result)

    for n, results in ns.items():
        results = sorted(
            results,
            key=lambda _: sum(_.execution_times_s.values()) / len(BENCHMARKED_FUNCS),
        )
        df = _relative_times(results)
        pprint(df)
        for path in export_charts(partial(_draw_chart, df), output_dir / CHART_PATH_NAME.format(style='{style}', n=n)):
            print(f'Chart written in {path}')


def bench_it(
    library: LibraryType,
    func_name: str,
    nside: int,
    n: int,
    precision: PrecisionType,
    rng: np.random.Generator,
) -> float:
    if precision == '32':
        dtype = np.dtype('float32')
    elif precision == '64':
        dtype = np.dtype('float64')
    else:
        raise ValueError(f'Invalid precision {precision}')

    # the inputs must be put on the device and the function compiled under the same x64 setting
    # as the timed calls, otherwise float64 inputs are silently truncated to float32
    with jax.enable_x64(precision == '64'):
        args = _get_args(library, func_name, nside, n, dtype, rng)
        func = _get_func(library, func_name, *args)
        return time_it(func)


def time_it(func: Callable[[], None]) -> float:
    timer = timeit.Timer(func)
    number, _ = timer.autorange()
    execution_time = min(timer.repeat(number=number)) / number
    return execution_time


def _relative_times(results: list[BenchmarkResult]) -> pd.DataFrame:
    """Return the times of the runs, relative to those of the first one, one row per run."""
    # I've used pandas because I was not able to do what I wanted with matplotlib alone
    df = pd.DataFrame(
        [
            [f'{res.library}[{res.processor_type}{res.precision}]']
            + [res.execution_times_s[_] for _ in BENCHMARKED_FUNCS]
            for res in results
        ],
        columns=['library'] + BENCHMARKED_FUNCS,
    )
    for func in BENCHMARKED_FUNCS:
        df[func] /= df[func][0]
    return df


def _draw_chart(df: pd.DataFrame) -> Figure:
    ax = df.plot.bar(x='library', title='Benchmark (lower is better)', rot=60)
    ax.legend(framealpha=0, loc='upper left')
    ax.set_yscale('log')
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.set_xlabel('')
    figure = ax.figure
    figure.tight_layout()
    return figure


def _get_args(
    library: str,
    func_name: str,
    nside: int,
    n: int,
    dtype: np.dtype,
    rng: np.random.Generator,
) -> tuple[ArrayLike]:
    if func_name in {'ang2vec', 'ang2pix', 'get_interp_weights'}:
        theta = rng.uniform(0, np.pi, size=n).astype(dtype)
        phi = rng.uniform(0, 2 * np.pi, size=n).astype(dtype)
        if func_name == 'ang2vec':
            args = (theta, phi)
        else:
            args = (nside, theta, phi)

    elif func_name == 'get_interp_val':
        # Generate a random map and interpolation points
        npix = 12 * nside**2
        m = rng.uniform(0, 10, size=npix).astype(dtype)
        theta = rng.uniform(0, np.pi, size=n).astype(dtype)
        phi = rng.uniform(0, 2 * np.pi, size=n).astype(dtype)
        args = (m, theta, phi)

    elif func_name in {'vec2ang', 'vec2pix'}:
        vec = rng.uniform(-np.pi, np.pi, size=(3, n))
        vec /= np.sqrt(np.sum(vec**2, axis=0))
        vec = vec.astype(dtype)
        if func_name == 'vec2ang':
            args = (vec.T.copy(),)
        else:
            args = (nside, vec[0], vec[1], vec[2])

    elif func_name in {'pix2ang', 'pix2vec', 'pix2xyf', 'ring2nest', 'nest2ring'}:
        pixels = rng.uniform(0, hp.nside2npix(nside), size=n).astype(int)
        args = (nside, pixels)

    elif func_name == 'xyf2pix':
        x = rng.uniform(0, nside, size=n).astype(int)
        y = rng.uniform(0, nside, size=n).astype(int)
        f = rng.uniform(0, 12, size=n).astype(int)
        args = (nside, x, y, f)

    elif func_name == 'reorder':
        npix = hp.nside2npix(nside)
        map_in = rng.uniform(size=npix)
        args = (map_in,)

    else:
        raise NotImplementedError

    if library == 'jax-healpy':
        args = tuple(jax.device_put(_) if isinstance(_, np.ndarray) else _ for _ in args)

    return args


def _get_func(library: str, func_name: str, *args: Any):
    if library == 'jax-healpy':
        import jax_healpy as module
    else:
        import healpy as module

    func = getattr(module, func_name)
    if library == 'healpy':
        if func_name == 'reorder':
            func_ = lambda: func(*args, r2n=True)
        else:
            func_ = lambda: func(*args)
    else:
        if func_name in {'pix2ang', 'vec2ang'}:

            def func_() -> None:
                theta, phi = func(*args)
                theta.block_until_ready()
                phi.block_until_ready()

        elif func_name == 'pix2xyf':

            def func_() -> None:
                x, y, f = func(*args)
                x.block_until_ready()
                y.block_until_ready()
                f.block_until_ready()

        elif func_name == 'reorder':

            def func_() -> None:
                func(*args, r2n=True).block_until_ready()

        elif func_name == 'get_interp_weights':

            def func_() -> None:
                p, w = func(*args)
                p.block_until_ready()
                w.block_until_ready()

        elif func_name == 'get_interp_val':

            def func_() -> None:
                result = func(*args)
                result.block_until_ready()

        else:

            def func_() -> None:
                func(*args).block_until_ready()

        func_()  # discard first call, which includes compilation

    return func_
