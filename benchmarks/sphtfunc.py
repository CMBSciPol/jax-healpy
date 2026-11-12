"""Benchmark of the spherical harmonic transforms.

The transforms of jax-healpy are timed for each transform backend (the ``method`` argument of the
functions), on the device that JAX uses, and those of healpy on the CPU, as a reference:

    python -m benchmarks sphtfunc run --nside 64 256 1024 --methods healpy jax ducc0

For each case, the run reports the time of the first call, which includes the compilation, the
minimum and median times of the following calls, the maximum difference with healpy and, on a GPU,
the peak memory of the device, and writes them to a YAML file in ``benchmarks/results/``. The
methods that the installed jax-healpy or the device do not support are reported as failed.

The transforms can also be timed under ``jax.vmap``, for several batch sizes, and under ``jax.grad``:

    python -m benchmarks sphtfunc run --nside 64 256 --methods jax ducc0 --batch 4 16 --grad

The gradient is that of half the squared norm of the transform, with respect to its input. Its
error is relative: it is that of the product of the gradient by the input, which is the squared
norm of the transform, taken from healpy.

The peak memory is that of the device since the start of the process: the figure of a case is not
lower than those of the cases that ran before it. To measure the memory of a single case, run it
alone, with ``--nside`` and ``--cases``.

healpy is timed first, before JAX is imported: once JAX has run a computation, its threads compete
with those of healpy and inflate its timings. ducc0 is timed through jax-healpy, in the process of
JAX, as it is used.

The chart command draws the time per call and the time of the first call against nside, for each
transform and method, from the results of one or several runs on the same device:

    python -m benchmarks sphtfunc chart
"""

import importlib.metadata
import os
import statistics
import sys
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Annotated, Any, Literal, get_args

import matplotlib.pyplot as plt
import numpy as np
import yaml
from cyclopts import App, Parameter
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, NullLocator

from ._common import RESULTS_PATH, cpu_name, export_charts, git_commit, slugify

CaseType = Literal['alm2map_T', 'alm2map_TEB', 'map2alm_T', 'map2alm_IQU']
CASES = get_args(CaseType)
HEADER = (
    f'{"nside":>6s}  {"case":<18s} {"method":<9s} {"first call":>10s} {"min":>10s} {"median":>10s} '
    f'{"max error":>10s} {"peak mem":>10s}'
)
# The methods in the order and with the color, marker and line style of the charts. jax_cuda is
# dashed, so that jax shows through: their calls take the same time.
METHOD_STYLES = {
    'healpy': ('0.5', 'o', '-'),
    'ducc0': ('C0', 'o', '-'),
    'jax': ('C1', 's', '-'),
    'jax_cuda': ('C2', 'D', '--'),
}
CHARTS = {
    'min': ('calls', 'Spherical harmonic transforms: time per call (lower is better)'),
    'first_call': ('first-call', 'Spherical harmonic transforms: first call, compilation included (lower is better)'),
}

# A list option takes the values that follow it: --nside 64 128 256
Several = Parameter(consume_multiple=True, negative=())

app = App(name='sphtfunc', help='Benchmark of the spherical harmonic transforms.')


@app.command
def run(
    *,
    nside: Annotated[tuple[int, ...], Several] = (64, 128, 256),
    methods: Annotated[tuple[str, ...], Several] = ('healpy', 'jax', 'ducc0'),
    cases: Annotated[tuple[CaseType, ...], Several] = CASES,
    precision: Literal[32, 64] = 64,
    n_iter: Annotated[int, Parameter(name='--iter')] = 3,
    lmax_factor: int = 3,
    batch: Annotated[tuple[int, ...], Several] = (),
    grad: bool = False,
    min_time: float = 1.0,
    max_repeat: int = 50,
    max_call_time: float = 120.0,
    output: Path | None = None,
    fail_on_error: bool = False,
) -> None:
    """Time the spherical harmonic transforms and write the results to a YAML file.

    Parameters
    ----------
    nside
        The resolutions of the maps.
    methods
        The transform backends: 'healpy' for healpy itself, and the methods of jax-healpy, 'jax',
        'jax_cuda' and 'ducc0'.
    cases
        The transforms to time.
    precision
        The precision of JAX, in bits.
    n_iter
        The iterations of map2alm.
    lmax_factor
        The maximum multipole is lmax = lmax_factor * nside - 1.
    batch
        Also time the transforms vmapped over batches of these sizes.
    grad
        Also time the gradients, with respect to the input, of half the squared norm of the transforms.
    min_time
        The minimum time spent per case, in seconds.
    max_repeat
        The maximum number of timed calls per case.
    max_call_time
        A case is skipped when its calls are expected to take longer, in seconds, given the time at the
        previous nside and a cost growing as nside^3.
    output
        The YAML file of the results. By default, a file of benchmarks/results/ named after the device,
        the methods, the resolutions and the precision.
    fail_on_error
        Exit with the status 1 if a case failed.
    """
    import healpy

    report = Report()
    cpu_count = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count()
    print(f'{cpu_name()}, {cpu_count} CPUs available to the process')
    print(f'healpy {healpy.__version__}, numpy {np.__version__}, OMP_NUM_THREADS={os.environ.get("OMP_NUM_THREADS")}')
    print(f'lmax = {lmax_factor} nside - 1, iter = {n_iter} for map2alm, precision of JAX: {precision} bits')
    print()
    print(HEADER)

    # ----- healpy: the inputs, the reference results and the reference timings
    inputs = {}
    for nside_ in nside:
        lmax = lmax_factor * nside_ - 1
        maps = np.random.default_rng(nside_).standard_normal((3, 12 * nside_**2))
        alms = healpy.map2alm(maps, lmax=lmax, iter=0)
        transforms = healpy_transforms(maps, alms, nside_, lmax, n_iter)
        expected = {}
        for case in cases:
            expected[case], _, tmin, tmedian = time_calls(transforms[case], min_time, max_repeat)
            if 'healpy' in methods:
                report.add(nside_, case, 'healpy', min=tmin, median=tmedian)
        inputs[nside_] = (maps, alms, expected)

    # ----- jax-healpy, for each method
    jax_methods = [method for method in methods if method != 'healpy']
    # s2fft reads its options from these variables when it is imported
    s2fft_options = {name: value for name, value in sorted(os.environ.items()) if name.startswith('S2FFT_')}
    environment = {'device': f'{cpu_name()} (cpu)'}
    if jax_methods:
        import jax

        jax.config.update('jax_enable_x64', precision == 64)
        device = jax.devices()[0]
        kind = cpu_name() if device.platform == 'cpu' else device.device_kind
        environment['device'] = f'{kind} ({device.platform})'
        print()
        print(
            f'jax-healpy {version("jax-healpy")}, jax {jax.__version__}, s2fft {version("s2fft")}, '
            f'ducc0 {version("ducc0")}, device: {environment["device"]}'
        )
        if s2fft_options:
            print('s2fft options:', ', '.join(f'{name}={value}' for name, value in s2fft_options.items()))
        if 'ducc0' in jax_methods and version('ducc0') != 'not installed':
            import ducc0

            environment['ducc0_threads'] = ducc0.misc.thread_pool_size()
            print(f'ducc0 uses {environment["ducc0_threads"]} threads')
        print(HEADER)

    for method in jax_methods:
        last = {}  # case -> (nside, time of a call)
        failed = {}  # case -> nside at which it failed
        unavailable = False
        for nside_ in nside:
            if unavailable:
                break
            lmax = lmax_factor * nside_ - 1
            maps, alms, expected = inputs[nside_]

            # the cases whose calls would take too long, given their time at the previous nside
            too_long = {}
            for case, (last_nside, last_time) in last.items():
                expected_time = last_time * (nside_ / last_nside) ** 3
                if expected_time > max_call_time:
                    too_long[case] = f'a call would take about {expected_time:.0f} s'
            if last and len(too_long) == len(last):
                for case, reason in too_long.items():
                    report.add(nside_, case, method, skipped=reason)
                continue

            transforms = jax_healpy_transforms(maps, alms, nside_, lmax, n_iter, method, precision, batch, grad)
            for case, get_transform in transforms.items():
                if case.split()[0] not in cases:
                    continue
                if case in too_long:
                    report.add(nside_, case, method, skipped=too_long[case])
                    continue
                if case in failed:
                    # a larger transform would fail as well, for instance for lack of memory
                    report.add(nside_, case, method, skipped=f'it failed at nside={failed[case]}')
                    continue
                try:
                    out, first, tmin, tmedian = time_calls(get_transform(), min_time, max_repeat)
                except Exception as exc:  # noqa: BLE001 (whatever fails, the other cases are still worth timing)
                    message = str(exc).strip().splitlines()[0] if str(exc).strip() else ''
                    report.add(nside_, case, method, failed=f'{type(exc).__name__}: {message}'[:160])
                    if not last:
                        # the first transform of the method failed: the method is not available
                        print(f'{"":6s}  the method {method!r} is not timed further')
                        unavailable = True
                        break
                    failed[case] = nside_
                    continue
                name = case.split()[0]
                if case.endswith(' grad'):
                    x = (alms if name.startswith('alm2map') else maps)[0 if name.endswith('_T') else ...]
                    error = gradient_error(np.asarray(out), x, expected[name])
                else:
                    if ' x' in case:
                        out = out[0]
                    error = float(np.max(np.abs(np.asarray(out) - expected[name])))
                report.add(
                    nside_,
                    case,
                    method,
                    first_call=first,
                    min=tmin,
                    median=tmedian,
                    max_error=error,
                    peak_memory=peak_memory(),
                )
                last[case] = (nside_, tmin)

    environment |= {
        'processor': cpu_name(),
        'cpu_count': cpu_count,
        'omp_num_threads': os.environ.get('OMP_NUM_THREADS'),
        's2fft_options': s2fft_options,
        'precision': precision,
        'iter': n_iter,
        'lmax_factor': lmax_factor,
        'git_commit': git_commit(),
        'versions': {name: version(name) for name in ('jax-healpy', 'jax', 'jaxlib', 's2fft', 'ducc0', 'healpy')},
    }
    if output is None:
        name = f'sphtfunc-{environment["device"]}-{"-".join(methods)}-nside{min(nside)}-{max(nside)}'
        if batch:
            name += f'-batch{"-".join(map(str, batch))}'
        if grad:
            name += '-grad'
        output = RESULTS_PATH / f'{slugify(name)}-precision{precision}.yaml'
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, 'w') as file:
        yaml.safe_dump({'environment': environment, 'results': report.records}, file, sort_keys=False)
    print(f'\nResults written in {output}')

    if fail_on_error and any('failed' in record for record in report.records):
        sys.exit(1)


@app.command
def chart(files: tuple[Path, ...] = (), *, output_dir: Path = RESULTS_PATH) -> None:
    """Draw the time per call and the time of the first call against nside, in light and dark styles.

    The results of the files are grouped by device and precision, and each group gets two charts:
    sphtfunc-calls-<style>-<group>.png and sphtfunc-first-call-<style>-<group>.png. When several runs
    time the same transform, method and nside, the charts show the minimum. The batched transforms and
    the gradients are not drawn.

    Parameters
    ----------
    files
        The YAML files of the results. By default, the files benchmarks/results/sphtfunc-*.yaml.
    output_dir
        The directory of the charts.
    """
    if not files:
        files = tuple(sorted(RESULTS_PATH.glob('sphtfunc-*.yaml')))
    if not files:
        sys.exit(f'No results in {RESULTS_PATH}: run python -m benchmarks sphtfunc run first.')
    for (device, precision), records in _load_records(files).items():
        group = slugify(f'{device}-precision{precision}')
        for measure, (name, title) in CHARTS.items():
            if not any(measure in timings for timings in records.values()):
                continue  # no first call is measured for healpy
            draw = partial(_draw_chart, records, measure, f'{title}\n{device}, {precision}-bit precision')
            for path in export_charts(draw, output_dir / f'sphtfunc-{name}-{{style}}-{group}.png'):
                print(f'Chart written in {path}')


class Report:
    def __init__(self) -> None:
        self.records = []

    def add(self, nside: int, case: str, method: str, **values: Any) -> None:
        record = {'nside': nside, 'case': case, 'method': method, **values}
        self.records.append(record)
        for status in ('skipped', 'failed'):
            if status in record:
                print(f'{nside:6d}  {case:<18s} {method:<9s} {status}: {record[status]}', flush=True)
                return
        error = '-' if record.get('max_error') is None else f'{record["max_error"]:.1e}'
        print(
            f'{nside:6d}  {case:<18s} {method:<9s} {format_time(record.get("first_call")):>10s} '
            f'{format_time(record["min"]):>10s} {format_time(record["median"]):>10s} {error:>10s} '
            f'{format_memory(record.get("peak_memory")):>10s}',
            flush=True,
        )


def time_calls(func: Callable[[], Any], min_time: float, max_repeat: int) -> tuple[Any, float, float, float]:
    """Return the output of ``func``, the time of its first call, and the min and median of the next ones."""
    start = time.perf_counter()
    out = func()
    first = time.perf_counter() - start
    times = []
    while len(times) < max_repeat and (not times or sum(times) < min_time):
        start = time.perf_counter()
        func()
        times.append(time.perf_counter() - start)
    return out, first, min(times), statistics.median(times)


def healpy_transforms(maps: np.ndarray, alms: np.ndarray, nside: int, lmax: int, n_iter: int) -> dict[str, Callable]:
    import healpy

    return {
        'alm2map_T': partial(healpy.alm2map, alms[0], nside, lmax=lmax),
        'alm2map_TEB': partial(healpy.alm2map, alms, nside, lmax=lmax),
        'map2alm_T': partial(healpy.map2alm, maps[0], lmax=lmax, iter=n_iter),
        'map2alm_IQU': partial(healpy.map2alm, maps, lmax=lmax, iter=n_iter),
    }


def jax_healpy_transforms(
    maps: np.ndarray,
    alms: np.ndarray,
    nside: int,
    lmax: int,
    n_iter: int,
    method: str,
    precision: int,
    batch: tuple[int, ...],
    grad: bool,
) -> dict[str, Callable[[], Callable]]:
    """The transforms of jax-healpy, each one as a function that returns the transform to time.

    The transform is bound to its input, which is on the device. The input of a batched transform is
    only allocated when the transform is requested, so that it does not weigh on the memory of the
    other cases.
    """
    import jax

    import jax_healpy as jhp

    real = np.float64 if precision == 64 else np.float32
    maps = jax.device_put(maps.astype(real))
    alms = jax.device_put(alms.astype(np.result_type(real, np.complex64)))
    alm2map = partial(jhp.alm2map, nside=nside, lmax=lmax, healpy_ordering=True, method=method)
    map2alm = partial(jhp.map2alm, lmax=lmax, iter=n_iter, healpy_ordering=True, method=method)
    cases = {
        'alm2map_T': (alm2map, alms[0]),
        'alm2map_TEB': (alm2map, alms),
        'map2alm_T': (map2alm, maps[0]),
        'map2alm_IQU': (map2alm, maps),
    }

    def bind(function: Callable, x: Any, size: int = 0) -> Callable:
        if size:
            x = jax.block_until_ready(jax.numpy.stack([x] * size))
        return partial(call_and_wait, partial(function, x))

    transforms = {case: partial(bind, function, x) for case, (function, x) in cases.items()}
    for size in batch:
        for case, (function, x) in cases.items():
            transforms[f'{case} x{size}'] = partial(bind, jax.jit(jax.vmap(function)), x, size)
    if grad:
        for case, (function, x) in cases.items():
            transforms[f'{case} grad'] = partial(bind, jax.jit(jax.grad(partial(half_squared_norm, function))), x)
    return transforms


def half_squared_norm(function: Callable, x: Any) -> Any:
    import jax.numpy as jnp

    y = function(x)
    return 0.5 * jnp.sum(jnp.real(y * jnp.conj(y)))


def call_and_wait(func: Callable[[], Any]) -> Any:
    import jax

    return jax.block_until_ready(func())


def gradient_error(gradient: np.ndarray, x: np.ndarray, expected: np.ndarray) -> float:
    """Return the relative error of the gradient of half the squared norm of a transform.

    The transform is linear, so that the gradient g at x satisfies Re <g, x> = |y|², where y is the
    transform of x, taken from healpy.
    """
    squared_norm = float(np.sum(np.abs(expected) ** 2))
    return abs(float(np.sum(gradient * x).real) - squared_norm) / squared_norm


def peak_memory() -> int | None:
    """Return the peak memory of the device since the start of the process, in bytes, if it is tracked."""
    import jax

    stats = jax.devices()[0].memory_stats()
    return stats.get('peak_bytes_in_use') if stats else None


def version(package: str) -> str:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return 'not installed'


def format_time(seconds: float | None) -> str:
    if seconds is None:
        return '-'
    if seconds < 1e-3:
        return f'{seconds * 1e6:.0f} us'
    if seconds < 1:
        return f'{seconds * 1e3:.3g} ms'
    if seconds < 1000:
        return f'{seconds:.3g} s'
    return f'{seconds:.0f} s'


def format_memory(size: int | None) -> str:
    if size is None:
        return '-'
    if size < 2**30:
        return f'{size / 2**20:.0f} MiB'
    return f'{size / 2**30:.3g} GiB'


def _load_records(files: tuple[Path, ...]) -> dict[tuple[str, int], dict[tuple[int, str, str], dict[str, float]]]:
    """Return the timings of the single transforms of the files, by device and precision.

    The timings of a group are keyed by (nside, case, method), and hold the minimum over the files of
    the time per call, 'min', and of the time of the first call, 'first_call', when it was measured.
    """
    groups = {}
    for file in files:
        data = yaml.safe_load(Path(file).read_text())
        environment = data['environment']
        records = groups.setdefault((environment['device'], environment['precision']), {})
        for record in data['results']:
            if ' ' in record['case'] or 'min' not in record:
                continue  # batched transform, gradient, skipped or failed case
            timings = records.setdefault((record['nside'], record['case'], record['method']), {})
            for measure in CHARTS:
                if record.get(measure) is not None:
                    timings[measure] = min(timings.get(measure, np.inf), record[measure])
    return groups


def _draw_chart(records: dict[tuple[int, str, str], dict[str, float]], measure: str, title: str) -> Figure:
    """Draw a panel per transform: the times of the methods against nside, on logarithmic axes."""
    nsides = sorted({nside for nside, _, _ in records})
    methods = [m for m in METHOD_STYLES if any(m == method and measure in t for (_, _, method), t in records.items())]
    figure, axes = plt.subplots(2, 2, figsize=(9, 7), sharex=True, sharey=True, layout='constrained')
    for ax, case in zip(axes.flat, CASES):
        for method in methods:
            color, marker, linestyle = METHOD_STYLES[method]
            times = [records.get((nside, case, method), {}).get(measure, np.nan) for nside in nsides]
            ax.plot(nsides, times, color=color, marker=marker, linestyle=linestyle, markersize=5, label=method)
        ax.set_title(case, fontsize='medium')
        ax.set_xscale('log', base=2)
        ax.set_yscale('log')
        ax.set_xticks(nsides, [str(nside) for nside in nsides])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda seconds, _: format_time(seconds)))
        ax.grid(True, which='major', alpha=0.3)
    for ax in axes[1]:
        ax.set_xlabel('nside')
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc='outside lower center', ncol=len(methods), frameon=False)
    figure.suptitle(title)
    return figure
