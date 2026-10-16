import numpy as np
import pytest

import autogalaxy as ag


def test__points_perturbed_from():
    pixel_scale = 1.0

    ellipse = ag.Ellipse(major_axis=1.0)

    points = ellipse.points_from_major_axis_from(pixel_scale=pixel_scale)

    multipole = ag.EllipseMultipole(m=4, multipole_comps=(0.0, 0.0))

    points_perturbed = multipole.points_perturbed_from(
        pixel_scale=pixel_scale, points=points, ellipse=ellipse
    )

    assert points_perturbed == pytest.approx(points, 1.0e-4)

    multipole = ag.EllipseMultipole(m=4, multipole_comps=(0.1, 0.2))

    points_perturbed = multipole.points_perturbed_from(
        pixel_scale=pixel_scale, points=points, ellipse=ellipse
    )

    assert points_perturbed[1, 0] == pytest.approx(-0.919384, 1.0e-4)
    assert points_perturbed[1, 1] == pytest.approx(0.298726, 1.0e-4)

    ellipse = ag.Ellipse(major_axis=1.5)

    points = ellipse.points_from_major_axis_from(pixel_scale=pixel_scale)

    multipole_scaled = ag.EllipseMultipoleScaled(
        m=4, scaled_multipole_comps=(0.1, 0.2), major_axis=1.5
    )

    points_perturbed = multipole_scaled.points_perturbed_from(
        pixel_scale=pixel_scale, points=points, ellipse=ellipse
    )

    assert points_perturbed[1, 0] == pytest.approx(-0.848528, 1.0e-4)
    assert points_perturbed[1, 1] == pytest.approx(0.848528, 1.0e-4)


def test__ellipse_multipole_scaled__points_perturbed_from__pinning():
    """
    Pinning test for EllipseMultipoleScaled.points_perturbed_from.

    Reference output was captured from the pre-refactor implementation (where
    specific_multipole_comps was derived at __init__ time). Post-refactor the
    derivation happens inside points_perturbed_from with xp threaded through;
    the algebraic result is identical to rtol=1e-10.
    """
    ellipse = ag.Ellipse(centre=(0.0, 0.0), ell_comps=(0.1, 0.05), major_axis=1.0)
    ms = ag.EllipseMultipoleScaled(m=4, scaled_multipole_comps=(0.05, 0.0), major_axis=1.0)
    points = np.array([[0.5, 0.5], [-0.3, 0.7]])

    out = ms.points_perturbed_from(pixel_scale=0.1, points=points, ellipse=ellipse, xp=np)

    expected = np.array(
        [[ 0.5                ,  0.5               ],
         [-0.3196725452322533,  0.7459026055419243]]
    )
    np.testing.assert_allclose(out, expected, rtol=1e-10)


def test__ellipse_multipole_shape__equals_scaled_with_phi_m_from_shape_angle():
    """
    `EllipseMultipoleShape` samples the shape angle s_m = phi_ellipse - phi_m; its points are
    `EllipseMultipoleScaled`'s with phi_m = phi_ellipse - s_m, for any ellipse angle.
    """
    from autogalaxy import convert

    m, k_scaled, shape_angle, major_axis = 3, 0.05, 20.0, 1.5
    points = np.array([[0.5, 0.5], [-0.3, 0.7], [1.2, -0.4]])

    for angle in (0.0, 30.0, 110.0):
        ellipse = ag.Ellipse(
            ell_comps=convert.ell_comps_from(axis_ratio=0.6, angle=angle), major_axis=major_axis
        )
        shape = ag.EllipseMultipoleShape(
            m=m,
            shape_multipole_comps=convert.multipole_comps_from(k_scaled, shape_angle, m),
            major_axis=major_axis,
        )
        scaled = ag.EllipseMultipoleScaled(
            m=m,
            scaled_multipole_comps=convert.multipole_comps_from(
                k_scaled, angle - shape_angle, m
            ),
            major_axis=major_axis,
        )

        np.testing.assert_allclose(
            shape.points_perturbed_from(pixel_scale=0.1, points=points, ellipse=ellipse),
            scaled.points_perturbed_from(pixel_scale=0.1, points=points, ellipse=ellipse),
            rtol=1.0e-10,
        )
        assert shape.get_shape_angle(ellipse) == pytest.approx(shape_angle)
        assert scaled.get_shape_angle(ellipse) == pytest.approx(shape_angle)

    boxy = ag.EllipseMultipoleShape(
        m=4, shape_multipole_comps=convert.multipole_comps_from(0.02, 50.0, 4)
    )
    assert boxy.get_shape_angle() == pytest.approx(-40.0)


def test__ellipse_multipole_shape__jax_matches_numpy():
    import jax.numpy as jnp
    from autogalaxy import convert

    ellipse = ag.Ellipse(ell_comps=(0.1, 0.05), major_axis=1.0)
    shape = ag.EllipseMultipoleShape(
        m=4, shape_multipole_comps=convert.multipole_comps_from(0.05, 10.0, 4), major_axis=1.0
    )
    points = np.array([[0.5, 0.5], [-0.3, 0.7]])

    np.testing.assert_allclose(
        np.asarray(
            shape.points_perturbed_from(pixel_scale=0.1, points=jnp.asarray(points), ellipse=ellipse, xp=jnp)
        ),
        shape.points_perturbed_from(pixel_scale=0.1, points=points, ellipse=ellipse),
        rtol=1.0e-10,
    )
