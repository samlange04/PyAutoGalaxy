"""
Tests of `PowerLawEllipticalMultipole` (see its module docstring for the definition).

The deflection and potential are a harmonic-expansion solution of the lens equation, so the
tests check them against the convergence by differentiation rather than against pinned
numbers: `kappa = (1/2) div(alpha)` through `LensCalc`'s Hessian and `alpha = grad(psi)`
through `deflections_2d_via_potential_2d_from`, for every order the lensing project fits
(m = 1, 3, 4) and slopes either side of, and exactly on, the isothermal value where the n = 1
harmonic is resonant. The circular limit, the rotation law, the JAX path and the like-for-like
match with the light's `EllipseMultipoleShape` are checked separately.
"""

import numpy as np
import pytest

import autogalaxy as ag
from autogalaxy import convert
from autogalaxy.operate.lens_calc import LensCalc

AXIS_RATIO = 0.6
ANGLE = 30.0
ELL_COMPS = convert.ell_comps_from(axis_ratio=AXIS_RATIO, angle=ANGLE)
EINSTEIN_RADIUS = 1.2
K_M = 0.05
SHAPE_ANGLE = 20.0

GRID = ag.Grid2DIrregular([[0.9, 0.4], [-0.6, 0.7], [0.3, -1.1], [1.3, 0.2], [-0.8, -0.9]])


def multipole_from(m, slope, axis_ratio=AXIS_RATIO, angle=ANGLE, centre=(0.0, 0.0)):
    return ag.mp.PowerLawEllipticalMultipole(
        m=m,
        centre=centre,
        ell_comps=convert.ell_comps_from(axis_ratio=axis_ratio, angle=angle),
        einstein_radius=EINSTEIN_RADIUS,
        slope=slope,
        shape_multipole_comps=convert.multipole_comps_from(K_M, SHAPE_ANGLE, m),
    )


@pytest.mark.parametrize("m", [1, 3, 4])
@pytest.mark.parametrize("slope", [1.7, 2.0, 2.4])
def test__convergence__matches_half_divergence_of_deflections(m, slope):
    mp = multipole_from(m=m, slope=slope, centre=(0.1, -0.05))

    convergence = np.asarray(mp.convergence_2d_from(grid=GRID))
    via_hessian = np.asarray(
        LensCalc.from_mass_obj(mp).convergence_2d_via_hessian_from(grid=GRID)
    )

    np.testing.assert_allclose(via_hessian, convergence, rtol=1.0e-5)


@pytest.mark.parametrize("m", [1, 3, 4])
@pytest.mark.parametrize("slope", [1.7, 2.0, 2.4])
def test__deflections__match_gradient_of_potential(m, slope):
    mp = multipole_from(m=m, slope=slope)

    grid = ag.Grid2D.uniform(shape_native=(40, 40), pixel_scales=0.01, origin=(0.9, 0.4))

    deflections = np.asarray(mp.deflections_yx_2d_from(grid=grid))
    via_potential = np.asarray(mp.deflections_2d_via_potential_2d_from(grid=grid))

    # `np.gradient` is second order inside and first order on the grid's edge, so the
    # finite-difference error is a few 1e-3 of the deflection; the Hessian test above is the
    # sharp one (1e-5).
    assert np.mean(np.abs(via_potential - deflections)) < 5.0e-3 * np.mean(np.abs(deflections))


@pytest.mark.parametrize("m", [3, 4])
def test__circular_limit__reduces_to_power_law_multipole(m):
    """
    At q = 1 the convergence is `PowerLawMultipole`'s with `k_circ = (3 - gamma)(gamma - 1) k_m`
    and `phi_m = -s_m`, and so are the deflections (no n = 1 content for m = 3, 4 at q = 1).
    """
    slope = 2.2

    elliptical = ag.mp.PowerLawEllipticalMultipole(
        m=m,
        einstein_radius=EINSTEIN_RADIUS,
        slope=slope,
        shape_multipole_comps=convert.multipole_comps_from(K_M, SHAPE_ANGLE, m),
    )
    circular = ag.mp.PowerLawMultipole(
        m=m,
        einstein_radius=EINSTEIN_RADIUS,
        slope=slope,
        multipole_comps=convert.multipole_comps_from(
            K_M * (3.0 - slope) * (slope - 1.0), -SHAPE_ANGLE, m
        ),
    )

    np.testing.assert_allclose(
        np.asarray(elliptical.convergence_2d_from(grid=GRID)),
        np.asarray(circular.convergence_2d_from(grid=GRID)),
        atol=1.0e-12,
    )
    np.testing.assert_allclose(
        np.asarray(elliptical.deflections_yx_2d_from(grid=GRID)),
        np.asarray(circular.deflections_yx_2d_from(grid=GRID)),
        atol=1.0e-12,
    )


def test__circular_limit__m_1_differs_from_power_law_multipole_by_a_constant_and_translation():
    """
    With the projection gauge, the m = 1 at q = 1 differs from `PowerLawMultipole` by a
    constant deflection (the Paugnat & Gilman counter-term, as before) plus the subtracted
    translation fields: `gamma_j T_j` with the coefficients the gauge itself solves
    (`_translation_projection`). The fit below recovers those coefficients to better than a
    percent with a machine-precision residual.
    """
    slope = 2.3

    elliptical = ag.mp.PowerLawEllipticalMultipole(
        m=1,
        einstein_radius=EINSTEIN_RADIUS,
        slope=slope,
        shape_multipole_comps=convert.multipole_comps_from(K_M, SHAPE_ANGLE, 1),
    )
    circular = ag.mp.PowerLawMultipole(
        m=1,
        einstein_radius=EINSTEIN_RADIUS,
        slope=slope,
        multipole_comps=convert.multipole_comps_from(
            K_M * (3.0 - slope) * (slope - 1.0), -SHAPE_ANGLE, 1
        ),
    )

    theta = np.linspace(0.0, 2.0 * np.pi, 48, endpoint=False)
    ring = ag.Grid2DIrregular(
        values=np.stack(
            [EINSTEIN_RADIUS * np.sin(theta), EINSTEIN_RADIUS * np.cos(theta)], axis=1
        )
    )

    difference = np.asarray(elliptical.deflections_yx_2d_from(grid=ring)) - np.asarray(
        circular.deflections_yx_2d_from(grid=ring)
    )

    # Translation fields T_j = d alpha_PL / d centre_j of the equivalent spherical power law.
    eps = 1.0e-5

    def pl_deflections(centre):
        return np.asarray(
            ag.mp.PowerLawSph(
                centre=centre, einstein_radius=EINSTEIN_RADIUS, slope=slope
            ).deflections_yx_2d_from(grid=ring)
        )

    field_y = (pl_deflections((eps, 0.0)) - pl_deflections((-eps, 0.0))) / (2.0 * eps)
    field_x = (pl_deflections((0.0, eps)) - pl_deflections((0.0, -eps))) / (2.0 * eps)

    constant = []
    beta = []
    residual_max = 0.0
    for component in range(2):
        design = np.stack(
            [np.ones_like(theta), field_y[:, component], field_x[:, component]], axis=1
        )
        solution, *_ = np.linalg.lstsq(design, difference[:, component], rcond=None)
        constant.append(solution[0])
        beta.append(solution[1:])
        residual_max = max(
            residual_max, np.abs(difference[:, component] - design @ solution).max()
        )

    assert residual_max < 1.0e-9 * np.abs(difference).max()
    gamma_y, gamma_x, _ = elliptical._translation_projection()
    np.testing.assert_allclose(
        np.mean(beta, axis=0), [gamma_y, gamma_x], rtol=1.0e-2
    )
    assert np.hypot(*constant) > 1.0e-3  # the counter-term constant is still there


def test__m_1_projection_gauge__no_translation_content_on_the_einstein_contour():
    """
    The gauge property: the gauged m = 1 deflections carry no component along the two
    centre-translation fields of the base power law on the Einstein-radius contour, so no
    centre shift can reproduce any part of them (the centre-multipole degeneracy is removed
    from the model family). Axis along x, so the sky frame is the major-axis frame.
    """
    axis_ratio = 0.6
    mp = ag.mp.PowerLawEllipticalMultipole(
        m=1,
        ell_comps=convert.ell_comps_from(axis_ratio=axis_ratio, angle=0.0),
        einstein_radius=EINSTEIN_RADIUS,
        slope=2.2,
        shape_multipole_comps=convert.multipole_comps_from(K_M, SHAPE_ANGLE, 1),
    )

    theta = np.linspace(0.0, 2.0 * np.pi, 96, endpoint=False)
    rho = axis_ratio / np.sqrt(
        axis_ratio**2 * np.cos(theta) ** 2 + np.sin(theta) ** 2
    )
    radius = mp.einstein_radius_major_from() * rho
    contour = ag.Grid2DIrregular(
        values=np.stack([radius * np.sin(theta), radius * np.cos(theta)], axis=1)
    )

    deflections = np.asarray(mp.deflections_yx_2d_from(grid=contour))

    # Translation fields of the same base power law, by finite differences of its centre.
    eps = 1.0e-5

    def pl_deflections(centre):
        return np.asarray(
            ag.mp.PowerLaw(
                centre=centre,
                ell_comps=convert.ell_comps_from(axis_ratio=axis_ratio, angle=0.0),
                einstein_radius=EINSTEIN_RADIUS,
                slope=2.2,
            ).deflections_yx_2d_from(grid=contour)
        )

    field_y = (pl_deflections((eps, 0.0)) - pl_deflections((-eps, 0.0))) / (2.0 * eps)
    field_x = (pl_deflections((0.0, eps)) - pl_deflections((0.0, -eps))) / (2.0 * eps)

    design = np.concatenate(
        [
            np.stack([field_y[:, 0], field_x[:, 0]], axis=1),
            np.stack([field_y[:, 1], field_x[:, 1]], axis=1),
        ]
    )
    target = np.concatenate([deflections[:, 0], deflections[:, 1]])
    beta, *_ = np.linalg.lstsq(design, target, rcond=None)
    residual = target - design @ beta

    # Nothing is absorbable: the residual is the full field and the fitted translation is zero.
    assert np.sqrt(np.mean(residual**2)) / np.sqrt(np.mean(target**2)) > 0.999
    assert np.hypot(*beta) < 1.0e-9

    # The gauged field is not itself zero: the lopsidedness orthogonal to translations remains.
    assert np.sqrt(np.mean(target**2)) > 1.0e-4

@pytest.mark.parametrize("m", [1, 3])
def test__regular_at_isothermal_slope(m):
    """The n = 1 harmonic is regularised: slope 2 is a smooth point, not a pole."""
    below = np.asarray(multipole_from(m=m, slope=2.0 - 1.0e-7).deflections_yx_2d_from(grid=GRID))
    at = np.asarray(multipole_from(m=m, slope=2.0).deflections_yx_2d_from(grid=GRID))
    above = np.asarray(multipole_from(m=m, slope=2.0 + 1.0e-7).deflections_yx_2d_from(grid=GRID))

    assert np.all(np.isfinite(at))
    np.testing.assert_allclose(below, at, rtol=1.0e-5)
    np.testing.assert_allclose(above, at, rtol=1.0e-5)
    assert np.max(np.abs(at)) < 1.0


def test__rotation__same_shape_components_rotate_with_the_ellipse():
    """
    The shape components are defined from the major axis, so rotating the ellipse (and the grid
    with it) leaves the shape components unchanged and rotates the deflections.
    """
    m, slope = 3, 2.2
    rotation = np.radians(ANGLE)

    aligned = multipole_from(m=m, slope=slope, angle=0.0)
    rotated = multipole_from(m=m, slope=slope, angle=ANGLE)

    y, x = GRID.array[:, 0], GRID.array[:, 1]
    rotated_grid = ag.Grid2DIrregular(
        np.stack(
            [y * np.cos(rotation) + x * np.sin(rotation), x * np.cos(rotation) - y * np.sin(rotation)],
            axis=-1,
        )
    )

    deflections_rotated = np.asarray(rotated.deflections_yx_2d_from(grid=rotated_grid))
    deflections_aligned = np.asarray(aligned.deflections_yx_2d_from(grid=GRID))
    ay, ax = deflections_aligned[:, 0], deflections_aligned[:, 1]
    expected = np.stack(
        [ay * np.cos(rotation) + ax * np.sin(rotation), ax * np.cos(rotation) - ay * np.sin(rotation)],
        axis=-1,
    )

    np.testing.assert_allclose(deflections_rotated, expected, atol=1.0e-12)
    np.testing.assert_allclose(
        np.asarray(rotated.convergence_2d_from(grid=rotated_grid)),
        np.asarray(aligned.convergence_2d_from(grid=GRID)),
        atol=1.0e-12,
    )


def test__shape_angle_and_phi_m():
    mp = multipole_from(m=4, slope=2.0)

    k_m, shape_angle = mp.k_m_and_shape_angle_from()

    assert k_m == pytest.approx(K_M)
    assert shape_angle == pytest.approx(SHAPE_ANGLE)
    assert mp.get_shape_angle() == pytest.approx(SHAPE_ANGLE)
    assert mp.phi_m_from() == pytest.approx(ANGLE - SHAPE_ANGLE)

    boxy = ag.mp.PowerLawEllipticalMultipole(
        m=4, shape_multipole_comps=convert.multipole_comps_from(K_M, 50.0, 4)
    )
    assert boxy.get_shape_angle() == pytest.approx(-40.0)


def test__convergence_func__is_the_azimuthal_mean():
    """`convergence_func` is the n = 0 harmonic: the azimuthal mean of the 2D convergence."""
    mp = multipole_from(m=4, slope=2.2)

    radius = 0.8
    angles = np.linspace(0.0, 2.0 * np.pi, 4096, endpoint=False)
    ring = ag.Grid2DIrregular(
        np.stack([radius * np.sin(angles), radius * np.cos(angles)], axis=-1)
    )
    azimuthal_mean = np.mean(np.asarray(mp.convergence_2d_from(grid=ring)))

    assert mp.convergence_func(np.array([radius]))[0] == pytest.approx(azimuthal_mean, rel=1.0e-8)
    assert abs(azimuthal_mean) > 1.0e-6  # an elliptical m=4 does carry a monopole

    odd = multipole_from(m=3, slope=2.2)
    assert odd.convergence_func(np.array([radius]))[0] == pytest.approx(0.0, abs=1.0e-12)


def test__jax__matches_numpy_and_differentiates_at_isothermal_slope():
    import jax
    import jax.numpy as jnp

    mp = multipole_from(m=3, slope=2.0, centre=(0.1, -0.05))

    np.testing.assert_allclose(
        np.asarray(mp.deflections_yx_2d_from(grid=GRID, xp=jnp)),
        np.asarray(mp.deflections_yx_2d_from(grid=GRID)),
        atol=1.0e-12,
    )
    np.testing.assert_allclose(
        np.asarray(mp.convergence_2d_from(grid=GRID, xp=jnp)),
        np.asarray(mp.convergence_2d_from(grid=GRID)),
        atol=1.0e-12,
    )
    np.testing.assert_allclose(
        np.asarray(mp.potential_2d_from(grid=GRID, xp=jnp)),
        np.asarray(mp.potential_2d_from(grid=GRID)),
        atol=1.0e-12,
    )

    def summed_deflections(shape_multipole_comps, ell_comps, slope):
        profile = ag.mp.PowerLawEllipticalMultipole(
            m=1,
            ell_comps=ell_comps,
            einstein_radius=EINSTEIN_RADIUS,
            slope=slope,
            shape_multipole_comps=shape_multipole_comps,
        )
        return jnp.sum(profile.deflections_yx_2d_from(grid=GRID, xp=jnp).array ** 2)

    gradients = jax.jit(jax.grad(summed_deflections, argnums=(0, 1, 2)))(
        jnp.asarray(convert.multipole_comps_from(K_M, SHAPE_ANGLE, 1)),
        jnp.asarray(ELL_COMPS),
        2.0,
    )

    for gradient in gradients:
        assert np.all(np.isfinite(np.asarray(gradient)))


def test__like_for_like__isodensity_contour_is_the_perturbed_isophote():
    """
    The contour of `PowerLaw` + `PowerLawEllipticalMultipole` through the major axis at radius
    `a` is the ellipse `Ellipse` + `EllipseMultipoleShape` draws for the same (q, A, k/a, s_m),
    to first order in k/a. The light's points are evaluated by the major-axis radius the mass
    model assigns them: on the contour that radius is constant.

    `Ellipse.y_from_major_axis_from` negates y (the fit's `DatasetInterp` undoes it when it
    samples the image), so the raw points are mirrored in y relative to the y-up frame the mass
    profiles use; the mirror is undone here before the mass model reads them.
    """
    m, slope, major_axis = 3, 2.1, 1.0

    ell_comps = convert.ell_comps_from(axis_ratio=AXIS_RATIO, angle=ANGLE)
    shape_comps = convert.multipole_comps_from(K_M, SHAPE_ANGLE, m)

    mass = ag.mp.PowerLaw(ell_comps=ell_comps, einstein_radius=EINSTEIN_RADIUS, slope=slope)
    multipole = ag.mp.PowerLawEllipticalMultipole(
        m=m,
        ell_comps=ell_comps,
        einstein_radius=EINSTEIN_RADIUS,
        slope=slope,
        shape_multipole_comps=shape_comps,
    )

    ellipse = ag.Ellipse(ell_comps=ell_comps, major_axis=major_axis)
    light = ag.EllipseMultipoleShape(m=m, shape_multipole_comps=shape_comps, major_axis=major_axis)
    points = light.points_perturbed_from(
        pixel_scale=0.01,
        points=ellipse.points_from_major_axis_from(pixel_scale=0.01),
        ellipse=ellipse,
    )
    points = ag.Grid2DIrregular(points * np.array([-1.0, 1.0]))

    convergence = np.asarray(mass.convergence_2d_from(grid=points)) + np.asarray(
        multipole.convergence_2d_from(grid=points)
    )
    # The major-axis radius the total convergence corresponds to, point by point.
    radius = (convergence / mass.einstein_radius_rescaled()) ** (-1.0 / (slope - 1.0))

    # Constant to first order in k/a: the spread is O(k^2) and would be O(k) if the two sides
    # disagreed on the shape, the angle convention or the amplitude normalisation.
    assert np.std(radius) < 0.1 * K_M * major_axis
    assert np.mean(radius) == pytest.approx(major_axis, abs=0.1 * K_M)

    wrong = ag.EllipseMultipoleShape(
        m=m,
        shape_multipole_comps=convert.multipole_comps_from(K_M, -SHAPE_ANGLE, m),
        major_axis=major_axis,
    )
    wrong_points = ag.Grid2DIrregular(
        wrong.points_perturbed_from(
            pixel_scale=0.01,
            points=ellipse.points_from_major_axis_from(pixel_scale=0.01),
            ellipse=ellipse,
        )
        * np.array([-1.0, 1.0])
    )
    wrong_convergence = np.asarray(mass.convergence_2d_from(grid=wrong_points)) + np.asarray(
        multipole.convergence_2d_from(grid=wrong_points)
    )
    wrong_radius = (wrong_convergence / mass.einstein_radius_rescaled()) ** (-1.0 / (slope - 1.0))

    assert np.std(wrong_radius) > 0.5 * K_M * major_axis
