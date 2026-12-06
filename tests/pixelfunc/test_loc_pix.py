import healpy
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import jax_healpy as hp


@pytest.mark.parametrize('nest', [False, True])
@pytest.mark.parametrize('nside', [1, 16, 256, 8192, 8388608])
def test_pix2loc_matches_healpy(nside: int, nest: bool) -> None:
    npix = hp.nside2npix(nside)
    pixels = np.unique(np.linspace(0, npix - 1, 1000).astype(np.int64))
    z, sin_theta, phi = hp.pix2loc(nside, pixels, nest=nest)
    # sin(theta) from the vector, which keeps full precision near both poles
    x, y, expected_z = healpy.pix2vec(nside, pixels, nest=nest)
    assert_allclose(z, expected_z, rtol=1e-15, atol=1e-15)
    assert_allclose(sin_theta, np.hypot(x, y), rtol=1e-14)
    assert_allclose(phi, healpy.pix2ang(nside, pixels, nest=nest)[1], rtol=1e-15)


@pytest.mark.parametrize('nside', [4096, 8192, 2**26, 2**29])
def test_pix2loc_cap_ring_boundaries_match_healpy(nside: int, x64: bool, cap_ring_boundaries: np.ndarray) -> None:
    z, _, phi = hp.pix2loc(nside, jnp.asarray(cap_ring_boundaries))
    # a pixel put in the adjacent ring is off by more than 1e-5 in z, and by much more in phi
    tolerance = 1e-15 if x64 else 1e-6
    assert_allclose(z, healpy.pix2vec(nside, cap_ring_boundaries)[2], rtol=tolerance, atol=tolerance)
    assert_allclose(phi, healpy.pix2ang(nside, cap_ring_boundaries)[1], rtol=tolerance)


@pytest.mark.parametrize('nest', [False, True])
def test_pix2loc_rejects_float_pixels(nest: bool) -> None:
    with pytest.raises(TypeError, match='ipix must be integers'):
        hp.pix2loc(16, np.array([3.7]), nest=nest)


@pytest.mark.parametrize('nest', [False, True])
@pytest.mark.parametrize('nside', [1, 16, 256, 8388608])
def test_loc2pix_pix2loc_roundtrip(nside: int, nest: bool) -> None:
    npix = hp.nside2npix(nside)
    pixels = np.unique(np.linspace(0, npix - 1, 1000).astype(np.int64))
    assert_array_equal(hp.loc2pix(nside, *hp.pix2loc(nside, pixels, nest=nest), nest=nest), pixels)


@pytest.mark.parametrize('nest', [False, True])
@pytest.mark.parametrize('nside', [1, 16, 256, 8388608])
def test_loc2pix_matches_healpy(nside: int, nest: bool) -> None:
    rng = np.random.default_rng(0)
    # include directions very close to the poles, where sin(theta) matters
    theta = np.concatenate(
        [rng.uniform(0, np.pi, 1000), rng.uniform(0, 1e-6, 10000), np.pi - rng.uniform(0, 1e-6, 10000)]
    )
    phi = rng.uniform(0, 2 * np.pi, theta.size)
    actual = hp.loc2pix(nside, jnp.cos(theta), jnp.sin(theta), phi, nest=nest)
    assert_array_equal(actual, healpy.ang2pix(nside, theta, phi, nest=nest))
