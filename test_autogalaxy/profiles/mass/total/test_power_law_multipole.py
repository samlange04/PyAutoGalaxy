import numpy as np
import pytest

import autogalaxy as ag

grid = ag.Grid2DIrregular([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [2.0, 4.0]])


def test__deflections_yx_2d_from__config_1():
    mp = ag.mp.PowerLawMultipole(
        m=4,
        centre=(0.1, 0.2),
        einstein_radius=2.0,
        slope=2.2,
        multipole_comps=(0.1, 0.2),
    )

    deflections = mp.deflections_yx_2d_from(grid=ag.Grid2DIrregular([[1.0, 0.0]]))

    assert deflections[0, 0] == pytest.approx(-0.036120991, 1e-3)
    assert deflections[0, 1] == pytest.approx(-0.0476260676, 1e-3)


def test__deflections_yx_2d_from__config_2():
    mp = ag.mp.PowerLawMultipole(
        m=4,
        centre=(0.2, 0.3),
        einstein_radius=3.0,
        slope=1.7,
        multipole_comps=(0.2, 0.3),
    )

    deflections = mp.deflections_yx_2d_from(grid=ag.Grid2DIrregular([[1.0, 0.0]]))

    assert deflections[0, 0] == pytest.approx(-0.096376665, 1e-3)
    assert deflections[0, 1] == pytest.approx(-0.1298677210, 1e-3)


def test__convergence_2d_from__config_1():
    mp = ag.mp.PowerLawMultipole(
        m=4,
        centre=(0.1, 0.2),
        einstein_radius=2.0,
        slope=2.2,
        multipole_comps=(0.1, 0.2),
    )

    convergence = mp.convergence_2d_from(grid=ag.Grid2DIrregular([[1.0, 0.0]]))

    assert convergence[0] == pytest.approx(0.25958037, 1e-3)


def test__convergence_2d_from__config_2():
    mp = ag.mp.PowerLawMultipole(
        m=4,
        centre=(0.2, 0.3),
        einstein_radius=3.0,
        slope=1.7,
        multipole_comps=(0.2, 0.3),
    )

    convergence = mp.convergence_2d_from(grid=ag.Grid2DIrregular([[1.0, 0.0]]))

    assert convergence[0] == pytest.approx(0.2875647, 1e-3)


def test__potential_2d_from():
    mp = ag.mp.PowerLawMultipole(
        m=4,
        centre=(0.1, 0.2),
        einstein_radius=2.0,
        slope=2.2,
        multipole_comps=(0.1, 0.2),
    )

    potential = mp.potential_2d_from(grid=ag.Grid2DIrregular([[1.0, 0.0]]))

    assert potential[0] == pytest.approx(0.0, 1e-3)


def test__convergence_func__returns_zero_monopole():
    """Regression: PowerLawMultipole overrides the abstract `convergence_func` to return
    the zero monopole. The multipole convergence is angle-dependent (cos(m(phi - phi_m)))
    so its azimuthal average is identically zero — a pure multipole encloses zero net
    azimuthally-symmetric mass. `convergence_func` is reached only by radial mass
    integration (`mass_integral` -> `mass_angular_within_circle_from`)."""

    import numpy as np

    mp = ag.mp.PowerLawMultipole(
        m=4,
        centre=(0.0, 0.0),
        einstein_radius=1.0,
        slope=2.0,
        multipole_comps=(0.1, 0.2),
    )

    assert mp.convergence_func(1.5) == pytest.approx(0.0, 1e-12)

    radii = np.array([0.1, 0.5, 1.0, 2.5])
    actual = mp.convergence_func(radii)
    assert actual.shape == radii.shape
    assert actual == pytest.approx(np.zeros_like(radii), 1e-12)

    # A pure multipole encloses zero net mass.
    assert mp.mass_angular_within_circle_from(radius=2.0) == pytest.approx(0.0, 1e-9)


def test__circular_multipole__shape_frame_equals_sky_frame_with_phi_m_from_shape_angle():
    """
    `PowerLawCircularMultipole` is `PowerLawMultipole` with the orientation given as the shape
    angle from the power law's major axis: the same perturbation for phi_m = A - s_m, at any A.
    """
    import numpy as np
    from autogalaxy import convert

    grid = ag.Grid2DIrregular([[0.9, 0.4], [-0.6, 0.7], [0.3, -1.1], [1.3, 0.2]])
    k_m, shape_angle = 0.05, 20.0
    for m in (1, 3, 4):
        for angle in (0.0, 30.0, 110.0):
            shape = ag.mp.PowerLawCircularMultipole(
                m=m,
                centre=(0.1, -0.05),
                ell_comps=convert.ell_comps_from(axis_ratio=0.6, angle=angle),
                einstein_radius=1.2,
                slope=2.2,
                shape_multipole_comps=convert.multipole_comps_from(k_m, shape_angle, m),
            )
            sky = ag.mp.PowerLawMultipole(
                m=m,
                centre=(0.1, -0.05),
                einstein_radius=1.2,
                slope=2.2,
                multipole_comps=convert.multipole_comps_from(k_m, angle - shape_angle, m),
            )
            np.testing.assert_allclose(
                np.asarray(shape.deflections_yx_2d_from(grid=grid)),
                np.asarray(sky.deflections_yx_2d_from(grid=grid)),
                atol=1.0e-12,
            )
            np.testing.assert_allclose(
                np.asarray(shape.convergence_2d_from(grid=grid)),
                np.asarray(sky.convergence_2d_from(grid=grid)),
                atol=1.0e-12,
            )
            assert shape.get_shape_angle() == pytest.approx(shape_angle)
            assert shape.phi_m_from() == pytest.approx(angle - shape_angle)


def test__circular_multipole__jax_matches_numpy():
    import numpy as np
    import jax.numpy as jnp
    from autogalaxy import convert

    grid = ag.Grid2DIrregular([[0.9, 0.4], [-0.6, 0.7]])
    mp = ag.mp.PowerLawCircularMultipole(
        m=3,
        ell_comps=convert.ell_comps_from(axis_ratio=0.6, angle=30.0),
        einstein_radius=1.2,
        slope=2.2,
        shape_multipole_comps=convert.multipole_comps_from(0.05, 20.0, 3),
    )
    np.testing.assert_allclose(
        np.asarray(mp.deflections_yx_2d_from(grid=grid, xp=jnp)),
        np.asarray(mp.deflections_yx_2d_from(grid=grid)),
        atol=1.0e-12,
    )
@pytest.mark.parametrize("slope", [2, 2.0, np.float64(2.0)])
def test_isothermal_dipole_rejected_at_construction(slope):
    with pytest.raises(ag.exc.ModelParameterException, match="m=1 / slope=2"):
        ag.mp.PowerLawMultipole(m=1, slope=slope, multipole_comps=(0.01, 0.0))


@pytest.mark.parametrize("m,slope", [(1, 1.9), (1, 2.1), (2, 2.0), (4, 2.0)])
def test_supported_multipoles_remain_finite(m, slope):
    profile = ag.mp.PowerLawMultipole(m=m, slope=slope, multipole_comps=(0.01, 0.0))
    grid = ag.Grid2DIrregular([(0.1, 0.2), (-0.3, 0.4)])
    assert np.isfinite(profile.deflections_yx_2d_from(grid).array).all()
