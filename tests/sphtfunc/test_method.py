import os
import sys
import warnings
from collections.abc import Callable
from pathlib import Path

import healpy as hp
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from pytest_mock import MockerFixture

import jax_healpy as jhp
from jax_healpy import _ducc0, sphtfunc

from .helpers import requires_ducc0, requires_s2fft

NSIDE = 8
LMAX = 2 * NSIDE - 1
NPIX = 12 * NSIDE**2
NALM = (LMAX + 1) * (LMAX + 2) // 2

# The transforms of ducc0 are compiled much faster than those of s2fft.
FASTEST_METHOD = 'ducc0' if _ducc0.is_available() else 'jax'

# These tests choose the methods themselves: they are run once, not once per default method.
pytestmark = pytest.mark.parametrize('default_method', [FASTEST_METHOD], indirect=True)

# The function itself: during the tests, the default_method fixture replaces it in the module.
select_default_method = sphtfunc._default_method

S2FFT_HAS_CONFIG = sphtfunc._s2fft_is_available() and hasattr(sphtfunc.s2fft, 'config')


def transforms(method: str | None) -> dict[str, Callable[[], object]]:
    """The functions that take a ``method`` argument, as calls without arguments."""
    L = LMAX + 1
    alm = jnp.zeros((L, 2 * L - 1), dtype=complex)
    m = jnp.zeros(12 * NSIDE**2)
    return {
        'alm2map': lambda: jhp.alm2map(alm, NSIDE, lmax=LMAX, method=method),
        'map2alm': lambda: jhp.map2alm(m, lmax=LMAX, method=method),
        'alm2map_spin': lambda: jhp.alm2map_spin([alm, alm], NSIDE, 2, lmax=LMAX, method=method),
        'map2alm_spin': lambda: jhp.map2alm_spin([m, m], 2, lmax=LMAX, method=method),
        'anafast': lambda: jhp.anafast(m, lmax=LMAX, method=method),
        'smoothing': lambda: jhp.smoothing(m, fwhm=0.1, lmax=LMAX, method=method),
        'synfast': lambda: jhp.synfast(jax.random.PRNGKey(0), jnp.ones(L), NSIDE, lmax=LMAX, method=method),
    }


FUNCTIONS = list(transforms('jax'))


@pytest.fixture
def installed(mocker: MockerFixture) -> Callable[..., None]:
    """Pretend that the transform libraries are installed or not, and choose the device of JAX.

    The selection of the default method is the real one, and it has not warned yet.
    """

    def set_installed(*, ducc0: bool, s2fft: bool, cuda: bool = False, backend: str = 'cpu') -> None:
        mocker.patch.object(_ducc0, 'is_available', return_value=ducc0)
        mocker.patch.object(sphtfunc, '_s2fft_is_available', return_value=s2fft)
        mocker.patch.object(sphtfunc, '_s2fft_cuda_is_available', return_value=s2fft and cuda)
        mocker.patch.object(jax, 'default_backend', return_value=backend)
        mocker.patch.object(sphtfunc, '_default_method', select_default_method)
        mocker.patch.object(sphtfunc, '_warned_slow_on_cpu', False)

    return set_installed


@pytest.mark.parametrize('name', FUNCTIONS)
def test_method_jax_healpy_is_rejected(name: str) -> None:
    """s2fft's method 'jax_healpy' cannot be compiled and ignores the spin: it is refused upfront."""
    with pytest.raises(ValueError, match="method='jax_healpy' is not supported"):
        transforms('jax_healpy')[name]()


@pytest.mark.parametrize('name', FUNCTIONS)
@pytest.mark.parametrize('method', ['numpy', 'JAX', ''])
def test_invalid_method(name: str, method: str) -> None:
    with pytest.raises(ValueError, match=f'Invalid method {method!r}'):
        transforms(method)[name]()


@pytest.mark.parametrize('name', FUNCTIONS)
def test_method_ducc0_requires_ducc0(name: str, installed: Callable[..., None]) -> None:
    installed(ducc0=False, s2fft=True)
    with pytest.raises(ImportError, match=r"Missing optional library 'ducc0'.*jax-healpy\[cpu\]"):
        transforms('ducc0')[name]()


@pytest.mark.parametrize('name', FUNCTIONS)
@pytest.mark.parametrize('method', ['jax', 'jax_cuda'])
def test_method_jax_requires_s2fft(name: str, method: str, installed: Callable[..., None]) -> None:
    installed(ducc0=True, s2fft=False)
    with pytest.raises(
        ImportError, match=rf"Missing optional library 's2fft', required by method='{method}'.*jax-healpy\[cuda13\]"
    ):
        transforms(method)[name]()


@pytest.mark.parametrize('name', FUNCTIONS)
@pytest.mark.parametrize('method', ['jax', 'jax_cuda'])
def test_method_jax_requires_x64(name: str, method: str, installed: Callable[..., None]) -> None:
    """In 32-bit precision, the transforms of s2fft are refused before they are traced."""
    installed(ducc0=True, s2fft=True)
    expected = rf"transforms of s2fft \(method='{method}'\) require 64-bit precision.*method='ducc0'"
    with jax.enable_x64(False), pytest.raises(RuntimeError, match=expected):
        transforms(method)[name]()


def test_default_method_jax_requires_x64(installed: Callable[..., None]) -> None:
    """The transforms of s2fft also require 64-bit precision when they are the default ones."""
    installed(ducc0=False, s2fft=True, backend='gpu')
    with jax.enable_x64(False), pytest.raises(RuntimeError, match=r"s2fft \(method='jax'\) require 64-bit precision"):
        transforms(None)['map2alm']()


@pytest.mark.parametrize(
    'ducc0, s2fft, cuda, backend, expected',
    [
        (True, True, True, 'gpu', 'jax_cuda'),
        (False, True, True, 'gpu', 'jax_cuda'),
        (True, True, True, 'cpu', 'ducc0'),
        (True, True, False, 'gpu', 'ducc0'),
        (True, False, False, 'gpu', 'ducc0'),
        (True, True, False, 'cpu', 'ducc0'),
        (True, False, False, 'cpu', 'ducc0'),
        (False, True, False, 'gpu', 'jax'),
    ],
)
def test_default_method(
    installed: Callable[..., None], ducc0: bool, s2fft: bool, cuda: bool, backend: str, expected: str
) -> None:
    """'jax_cuda' is the default on a GPU with the CUDA plugin of s2fft, ducc0 otherwise, then 'jax'."""
    installed(ducc0=ducc0, s2fft=s2fft, cuda=cuda, backend=backend)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert select_default_method() == expected


def test_default_method_warns_on_cpu_without_ducc0(installed: Callable[..., None]) -> None:
    """s2fft is used on CPU when ducc0 is missing, with a warning that tells how to install it, emitted once."""
    installed(ducc0=False, s2fft=True)
    with pytest.warns(UserWarning, match=r'slower there than ducc0.*pip install "jax-healpy\[cpu\]"'):
        assert select_default_method() == 'jax'
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert select_default_method() == 'jax'


def test_default_method_warning_designates_the_caller(installed: Callable[..., None]) -> None:
    installed(ducc0=False, s2fft=True)
    alm = jnp.zeros((LMAX + 1, 2 * LMAX + 1), dtype=complex)
    # pixwin is refused after the method is selected, before any transform
    with pytest.warns(UserWarning, match='slower there than ducc0') as record, pytest.raises(NotImplementedError):
        jhp.alm2map(alm, NSIDE, lmax=LMAX, pixwin=True)
    filenames = [warning.filename for warning in record if 'slower there than ducc0' in str(warning.message)]
    assert filenames == [__file__]


def test_explicit_method_jax_does_not_warn(installed: Callable[..., None]) -> None:
    installed(ducc0=False, s2fft=True)
    alm = jnp.zeros((LMAX + 1, 2 * LMAX + 1), dtype=complex)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        with pytest.raises(NotImplementedError):
            jhp.alm2map(alm, NSIDE, lmax=LMAX, pixwin=True, method='jax')


@pytest.mark.parametrize('device', [jax.devices('cpu')[0], 'cpu'])
def test_default_method_follows_the_default_device(installed: Callable[..., None], device: object) -> None:
    """On a GPU host, the computations sent to the CPU by jax.default_device use ducc0."""
    installed(ducc0=True, s2fft=True, cuda=True, backend='gpu')
    assert select_default_method() == 'jax_cuda'
    with jax.default_device(device):
        assert select_default_method() == 'ducc0'


@pytest.mark.parametrize('backend', ['cpu', 'gpu'])
@pytest.mark.parametrize('name', FUNCTIONS)
def test_default_method_requires_a_library(name: str, backend: str, installed: Callable[..., None]) -> None:
    installed(ducc0=False, s2fft=False, backend=backend)
    with pytest.raises(ImportError, match=r'require an optional library.*jax-healpy\[cpu\].*jax-healpy\[cuda13\]'):
        transforms(None)[name]()


def test_functions_without_transform_need_no_library(installed: Callable[..., None]) -> None:
    """Without s2fft nor ducc0, the functions that do not transform anything still work."""
    installed(ducc0=False, s2fft=False)
    cl = 1 / (jnp.arange(LMAX + 1) + 1.0)
    for healpy_ordering in [False, True]:
        alm = jhp.synalm(jax.random.PRNGKey(0), cl, lmax=LMAX, healpy_ordering=healpy_ordering)
        alms = jhp.synalm(jax.random.PRNGKey(0), [cl, 0 * cl, cl, cl], lmax=LMAX, healpy_ordering=healpy_ordering)
        assert alms.shape == (3, *alm.shape)
        assert jhp.alm2cl(alm, healpy_ordering=healpy_ordering).shape == (LMAX + 1,)
        assert jhp.almxfl(alm, cl, healpy_ordering=healpy_ordering).shape == alm.shape
        assert jhp.smoothalm(alm, fwhm=0.1, pol=False, healpy_ordering=healpy_ordering).shape == alm.shape
    assert jhp.gauss_beam(0.1, lmax=LMAX).shape == (LMAX + 1,)


@pytest.mark.parametrize('name', FUNCTIONS)
def test_default_method_is_used(mocker: MockerFixture, name: str) -> None:
    """Without method, the functions use the default backend, even if it changed since they were compiled."""
    transforms(None)[name]()

    mocker.patch.object(sphtfunc, '_default_method', side_effect=RuntimeError('The default method is requested.'))
    with pytest.raises(RuntimeError, match='The default method is requested'):
        transforms(None)[name]()
    transforms(FASTEST_METHOD)[name]()


def test_jitted_function_methods_are_kept() -> None:
    """lower and eval_shape of the jitted functions still work, with the default method resolved."""
    L = LMAX + 1
    alm = jnp.zeros((L, 2 * L - 1), dtype=complex)
    m = jnp.zeros(NPIX)
    assert jhp.map2alm.eval_shape(m, lmax=LMAX).shape == (L, 2 * L - 1)
    compiled = jhp.alm2map.lower(alm, NSIDE, lmax=LMAX).compile()
    np.testing.assert_array_equal(compiled(alm), jhp.alm2map(alm, NSIDE, lmax=LMAX))


@pytest.mark.parametrize('method', [None, 'ducc0'])
def test_broken_ducc0_raises_its_import_error(
    mocker: MockerFixture, installed: Callable[..., None], tmp_path: Path, method: str | None
) -> None:
    """A ducc0 that cannot be imported is not replaced by s2fft: its import error is raised."""
    package = tmp_path / 'ducc0'
    package.mkdir()
    (package / '__init__.py').write_text("raise ImportError('built for another processor')")
    mocker.patch.object(sys, 'path', [str(tmp_path), *sys.path])
    mocker.patch.dict(sys.modules)
    sys.modules.pop('ducc0', None)
    installed(ducc0=True, s2fft=True)
    L = LMAX + 1
    alm = jnp.zeros((L, 2 * L - 1), dtype=complex)
    with pytest.raises(ImportError, match='ducc0 is installed but cannot be imported: built for another processor'):
        jhp.alm2map(alm, NSIDE, lmax=LMAX, method=method)


def test_method_can_be_positional() -> None:
    L = LMAX + 1
    alm = jnp.zeros((L, 2 * L - 1), dtype=complex)
    with pytest.raises(ValueError, match="Invalid method 'numpy'"):
        jhp.alm2map(alm, NSIDE, LMAX, None, False, 0.0, None, True, False, 'numpy')


@requires_ducc0
@requires_s2fft
@pytest.mark.parametrize('healpy_ordering', [False, True])
def test_methods_agree(healpy_ordering: bool) -> None:
    """The two backends return the same alms and maps, with the same dtypes, in both alm orderings."""
    nside = NSIDE
    lmax = 3 * nside - 1
    iqu = np.random.RandomState(0).randn(3, hp.nside2npix(nside))

    alms = {
        method: jhp.map2alm(iqu, lmax=lmax, iter=1, healpy_ordering=healpy_ordering, method=method)
        for method in ('jax', 'ducc0')
    }
    assert alms['ducc0'].shape == alms['jax'].shape
    assert alms['ducc0'].dtype == alms['jax'].dtype
    np.testing.assert_allclose(alms['ducc0'], alms['jax'], atol=1e-12, rtol=0)

    maps = {
        method: jhp.alm2map(alms['jax'], nside, lmax=lmax, healpy_ordering=healpy_ordering, method=method)
        for method in ('jax', 'ducc0')
    }
    assert maps['ducc0'].shape == maps['jax'].shape
    assert maps['ducc0'].dtype == maps['jax'].dtype
    np.testing.assert_allclose(maps['ducc0'], maps['jax'], atol=1e-10, rtol=0)


@requires_ducc0
@requires_s2fft
@pytest.mark.parametrize('healpy_ordering', [False, True])
def test_map2alm_transpose_matches_s2fft(healpy_ordering: bool) -> None:
    """jax.linear_transpose gives the same transpose of map2alm with both backends."""
    maps = jnp.asarray(np.random.RandomState(0).randn(NPIX))

    def transposed(method: str) -> jax.Array:
        def func(x):
            return jhp.map2alm(x, lmax=LMAX, iter=1, healpy_ordering=healpy_ordering, method=method)

        rng = np.random.RandomState(1)
        shape = func(maps).shape
        cotangent = jnp.asarray(rng.randn(*shape) + 1j * rng.randn(*shape))
        return jax.linear_transpose(func, maps)(cotangent)[0]

    np.testing.assert_allclose(transposed('ducc0'), transposed('jax'), atol=1e-13, rtol=0)


@requires_ducc0
@requires_s2fft
def test_gradients_match_s2fft() -> None:
    """The derivatives through the transforms are the same with both backends."""
    iqu = jnp.asarray(np.random.RandomState(0).randn(3, NPIX))

    def gradient(method: str) -> jax.Array:
        def loss(x):
            alms = jhp.map2alm(x, lmax=LMAX, iter=1, method=method)
            return jnp.sum(jnp.abs(alms) ** 2) + jnp.sum(jhp.alm2map(alms, NSIDE, lmax=LMAX, method=method) ** 3)

        return jax.grad(loss)(iqu)

    expected = gradient('jax')
    assert jnp.abs(expected).max() > 1e-3
    np.testing.assert_allclose(gradient('ducc0'), expected, atol=1e-12, rtol=0)


@requires_ducc0
@pytest.mark.parametrize('dtype', [np.float32, np.int32])
def test_map2alm_promotes_to_default_precision(dtype: type) -> None:
    """Like those of s2fft, the transforms are computed in the default precision of JAX."""
    maps = jnp.asarray(np.random.RandomState(0).randint(-5, 5, NPIX), dtype=dtype)
    alms = jhp.map2alm(maps, lmax=LMAX, iter=0, healpy_ordering=True, method='ducc0')
    assert alms.dtype == jnp.complex128
    expected = hp.map2alm(np.asarray(maps, dtype=float), lmax=LMAX, iter=0)
    np.testing.assert_allclose(alms, expected, atol=1e-14, rtol=0)

    out = jhp.alm2map(alms.astype(jnp.complex64), NSIDE, lmax=LMAX, healpy_ordering=True, method='ducc0')
    assert out.dtype == jnp.float64


@requires_ducc0
def test_alm2map_wrong_size() -> None:
    with pytest.raises(ValueError, match='The alms have 135 coefficients, instead of 136 for lmax=15'):
        jhp.alm2map(jnp.zeros(NALM - 1, dtype=complex), NSIDE, lmax=LMAX, healpy_ordering=True, method='ducc0')


@requires_ducc0
@pytest.mark.parametrize('shape', [(NALM,), (LMAX + 1, 2 * LMAX), (LMAX, 2 * LMAX + 1)])
def test_alm2map_wrong_shape(shape: tuple[int, ...]) -> None:
    """In the 2-D ordering, alms of another shape are refused, such as alms in the healpy ordering."""
    expected = rf'The alms have the shape \({shape[0]},.*instead of \(16, 31\) for lmax=15. Pass healpy_ordering=True'
    with pytest.raises(ValueError, match=expected):
        jhp.alm2map(jnp.zeros(shape, dtype=complex), NSIDE, lmax=LMAX, method='ducc0')
    with pytest.raises(ValueError, match='The alms have the shape'):
        zeros = jnp.zeros(shape, dtype=complex)
        jhp.alm2map_spin([zeros, zeros], NSIDE, 2, lmax=LMAX, method='ducc0')


@requires_ducc0
def test_single_precision_mode() -> None:
    """Without 64-bit precision, the transforms run in single precision."""
    maps = np.random.RandomState(0).randn(NPIX)
    expected = hp.map2alm(maps, lmax=LMAX, iter=0)
    with jax.enable_x64(False), warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)  # the warning of jax-healpy about 32-bit precision
        alms = jhp.map2alm(jnp.asarray(maps), lmax=LMAX, iter=0, healpy_ordering=True, method='ducc0')
        assert alms.dtype == jnp.complex64
        out = jhp.alm2map(alms, NSIDE, lmax=LMAX, healpy_ordering=True, method='ducc0')
        assert out.dtype == jnp.float32
    np.testing.assert_allclose(alms, expected, atol=1e-6, rtol=0)
    np.testing.assert_allclose(out, hp.alm2map(expected, NSIDE, lmax=LMAX), atol=1e-4, rtol=0)


S2FFT_OPTIONS = {
    'S2FFT_EXP_PM_PSHT_ENABLE': True,
    'S2FFT_EXP_PM_PSHT_LEGENDRE': True,
    'S2FFT_EXP_PM_PSHT_LEGENDRE_PRICE_MCEWEN': False,
}


class FakeS2fftConfig:
    """The options of s2fft.config, restricted to those that a version of s2fft knows."""

    def __init__(self, names: list[str]) -> None:
        self.values = dict.fromkeys(names, 'unset')

    def read(self, name: str) -> object:
        return self.values[name]

    def update(self, name: str, value: object) -> None:
        if name not in self.values:
            raise KeyError(name)
        self.values[name] = value


def test_set_s2fft_options(mocker: MockerFixture) -> None:
    """jax-healpy runs 'jax_cuda' on the CUDA kernels of s2fft, with the classical recursion."""
    mocker.patch.dict(os.environ, clear=True)
    config = FakeS2fftConfig(list(S2FFT_OPTIONS))
    sphtfunc._set_s2fft_options(config)
    assert config.values == S2FFT_OPTIONS


def test_set_s2fft_options_keeps_the_environment(mocker: MockerFixture) -> None:
    """An option set by its environment variable, which s2fft read at import, is left alone."""
    mocker.patch.dict(os.environ, {'S2FFT_EXP_PM_PSHT_ENABLE': '0'}, clear=True)
    config = FakeS2fftConfig(list(S2FFT_OPTIONS))
    sphtfunc._set_s2fft_options(config)
    assert config.values == S2FFT_OPTIONS | {'S2FFT_EXP_PM_PSHT_ENABLE': 'unset'}


def test_set_s2fft_options_without_the_options(mocker: MockerFixture) -> None:
    """An s2fft without some of these options, or without options at all, is left as it is."""
    mocker.patch.dict(os.environ, clear=True)
    config = FakeS2fftConfig(['S2FFT_EXP_PM_PSHT_ENABLE'])
    sphtfunc._set_s2fft_options(config)
    assert config.values == {'S2FFT_EXP_PM_PSHT_ENABLE': True}
    sphtfunc._set_s2fft_options(None)


@pytest.mark.skipif(not S2FFT_HAS_CONFIG, reason='the installed s2fft has no options')
def test_s2fft_options_are_set() -> None:
    """Importing jax-healpy sets the options of the installed s2fft, unless the environment sets them."""
    for name, value in S2FFT_OPTIONS.items():
        if name not in os.environ:
            assert sphtfunc.s2fft.config.read(name) is value


@requires_s2fft
@pytest.mark.parametrize('legendre_kernels', [False, True])
@pytest.mark.parametrize('method', ['jax', 'jax_cuda'])
@pytest.mark.parametrize('spin, forward', [(0, False), (0, True), (2, False)])
def test_s2fft_precomps(mocker: MockerFixture, legendre_kernels: bool, method: str, spin: int, forward: bool) -> None:
    """The coefficients of the recursions are passed to s2fft, unless its CUDA kernels compute the Legendre step.

    The kernels of s2fft apply only to the transforms without precomputed coefficients.
    """
    mocker.patch.object(sphtfunc, '_s2fft_legendre_kernels', return_value=legendre_kernels)
    precomps = sphtfunc._s2fft_precomps(LMAX + 1, spin, NSIDE, forward, method)
    if method == 'jax_cuda' and legendre_kernels:
        assert precomps is None
    else:
        expected = sphtfunc.generate_precomputes_jax(LMAX + 1, spin, 'healpix', NSIDE, forward)
        assert len(precomps) == len(expected)
        for actual, reference in zip(precomps, expected):
            np.testing.assert_array_equal(actual, reference)


@pytest.mark.parametrize('config, expected', [(None, False), ({'S2FFT_EXP_PM_PSHT_LEGENDRE': True}, True)])
def test_s2fft_legendre_kernels(mocker: MockerFixture, config: dict | None, expected: bool) -> None:
    """The Legendre step runs on the kernels of s2fft only with an s2fft that has the option, and with the option on."""
    fake = None
    if config is not None:
        fake = FakeS2fftConfig(list(config))
        fake.values.update(config)
    mocker.patch.object(sphtfunc, 's2fft', mocker.Mock(config=fake), create=True)
    assert sphtfunc._s2fft_legendre_kernels() is expected
