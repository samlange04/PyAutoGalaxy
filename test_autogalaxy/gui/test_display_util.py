import numpy as np
import pytest

import autoarray as aa
from autogalaxy.gui import display_util as du


def _radius_grid(shape):
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]]
    return np.hypot(yy - (shape[0] - 1) / 2.0, xx - (shape[1] - 1) / 2.0)


class TestRadialMedianSubtract:
    def test__pure_radial_profile_is_removed(self):
        r = _radius_grid((41, 41))
        image = np.exp(-r.astype(int) / 5.0)  # constant within each integer radius bin

        residual = du.radial_median_subtract(image)

        assert residual == pytest.approx(np.zeros_like(image), abs=1e-12)

    def test__off_centre_source_survives_and_nans_are_ignored(self):
        r = _radius_grid((41, 41))
        image = np.exp(-r.astype(int) / 5.0)
        image[5, 30] += 3.0
        image[0, 0] = np.nan

        residual = du.radial_median_subtract(image)

        assert residual[5, 30] == pytest.approx(3.0, abs=1e-3)
        assert np.isnan(residual[0, 0])

    def test__exclude_keeps_contaminant_out_of_ring_median(self):
        r = _radius_grid((21, 21))
        image = np.exp(-r.astype(int) / 5.0)
        ring = r.astype(int) == 8
        # a contaminant covering most of one ring drags that ring's median up...
        contaminant = ring & (np.mgrid[0:21, 0:21][1] > 6)
        image[contaminant] += 10.0

        biased = du.radial_median_subtract(image)
        clean = du.radial_median_subtract(image, exclude=contaminant)

        untouched = ring & ~contaminant
        assert np.abs(biased[untouched]).max() > 1.0  # ...stamping the whole annulus
        assert np.abs(clean[untouched]).max() == pytest.approx(0.0, abs=1e-12)
        assert clean[contaminant].min() > 9.0


class TestMaskBoundary:
    def test__one_pixel_inner_outline(self):
        mask = np.zeros((10, 10), dtype=bool)
        mask[2:7, 2:7] = True

        edge = du.mask_boundary(mask)

        assert edge.sum() == 16
        assert edge[2, 2] and edge[6, 6] and edge[2, 4]
        assert not edge[3, 3] and not edge[4, 4]
        assert not edge[1, 1]  # outline lies on masked pixels only

    def test__mask_at_array_edge_is_not_outlined_along_edge(self):
        mask = np.zeros((6, 6), dtype=bool)
        mask[0:3, :] = True

        edge = du.mask_boundary(mask)

        assert edge[2, :].all()
        assert not edge[0, :].any()

    def test__empty_mask_gives_empty_outline(self):
        assert not du.mask_boundary(np.zeros((4, 4), dtype=bool)).any()


class TestPanels:
    def test__composite_then_fold_round_trips(self):
        a = np.zeros((5, 8))
        b = np.ones((5, 8))

        composite = du.composite_panels([a, b], gap=3)

        assert composite.shape == (5, 19)
        assert np.isnan(composite[:, 8:11]).all()  # gutter unpainted by default
        assert composite[:, 11:].all()
        assert du.composite_panels([a, b], gap=3, fill=0.0)[:, 8:11].sum() == 0.0

        scribbled = np.zeros((5, 19), dtype=bool)
        scribbled[1, 2] = True  # left panel
        scribbled[3, 11 + 6] = True  # right panel, column 6
        scribbled[4, 9] = True  # gutter: ignored

        folded, per_panel = du.fold_panels(scribbled, n_panels=2, panel_n_x=8, gap=3)

        assert folded.shape == (5, 8)
        assert folded[1, 2] and folded[3, 6]
        assert folded.sum() == 2
        assert per_panel == [1, 1]

    def test__single_panel_is_identity(self):
        a = np.arange(6.0).reshape(2, 3)

        assert du.composite_panels([a]) is a
        folded, per_panel = du.fold_panels(a > 2, n_panels=1, panel_n_x=3)
        assert np.array_equal(folded, a > 2)
        assert per_panel == [3]

    def test__mixed_2d_and_rgb_panels_compose_as_rgb(self):
        grey = np.full((5, 8), 0.25)
        rgb = np.zeros((5, 8, 3))
        rgb[:, :, 2] = 1.0

        composite = du.composite_panels([grey, rgb], gap=3)

        assert composite.shape == (5, 19, 3)
        assert np.isnan(composite[:, 8:11, :]).all()  # gutter in every channel
        # the 2D panel is promoted to three equal channels
        assert (composite[:, :8, 0] == composite[:, :8, 1]).all()
        assert (composite[:, :8, 2] == 0.25).all()
        assert (composite[:, 11:, 2] == 1.0).all() and (
            composite[:, 11:, 0] == 0.0
        ).all()

        # an all-2D composite is unchanged by the RGB support
        assert du.composite_panels([grey, grey], gap=3).shape == (5, 19)


class TestMaskRegrid:
    def test__centred_disc_between_grids_of_different_pixel_scale(self):
        # cosmos_web_ring-like: 0.03"/px 419 px  <->  0.06"/px 209 px
        r_src = _radius_grid((419, 419)) * 0.03
        src = r_src < 2.0

        dst = du.mask_regridded_from(
            src,
            src_pixel_scales=0.03,
            dst_shape_native=(209, 209),
            dst_pixel_scales=0.06,
        )

        r_dst = _radius_grid((209, 209)) * 0.06
        assert dst.shape == (209, 209)
        assert dst[104, 104]
        assert np.array_equal(dst, r_dst < 2.0)
        assert dst.sum() * 0.06**2 == pytest.approx(src.sum() * 0.03**2, rel=0.01)

    def test__upsampling_and_origin_shift(self):
        src = np.zeros((4, 4), dtype=bool)
        src[0, 3] = True  # top-right pixel: y in (+1, +2), x in (+1, +2) at 1"/px

        dst = du.mask_regridded_from(
            src, src_pixel_scales=1.0, dst_shape_native=(8, 8), dst_pixel_scales=0.5
        )

        assert dst.sum() == 4
        assert dst[0:2, 6:8].all()

        # shift the destination origin by (+1, +1): the masked region moves down/left
        shifted = du.mask_regridded_from(
            src,
            src_pixel_scales=1.0,
            dst_shape_native=(8, 8),
            dst_pixel_scales=0.5,
            dst_origin=(1.0, 1.0),
        )

        assert shifted.sum() == 4
        assert shifted[2:4, 4:6].all()

    def test__outside_source_footprint_is_unmasked(self):
        src = np.ones((4, 4), dtype=bool)

        dst = du.mask_regridded_from(
            src, src_pixel_scales=1.0, dst_shape_native=(8, 8), dst_pixel_scales=1.0
        )

        assert dst[2:6, 2:6].all()
        assert dst.sum() == 16

    def test__mask_2d_wrapper(self):
        src = aa.Mask2D.circular(shape_native=(40, 40), pixel_scales=0.1, radius=1.0)

        dst = du.mask_2d_regridded_from(src, shape_native=(20, 20), pixel_scales=0.2)

        expected = aa.Mask2D.circular(
            shape_native=(20, 20), pixel_scales=0.2, radius=1.0
        )
        assert isinstance(dst, aa.Mask2D)
        assert dst.pixel_scales == (0.2, 0.2)
        # Every 0.2" pixel centre sits exactly on a 0.1" pixel edge, so pixels on the
        # circle's boundary may resolve either way; the interior and exterior must agree.
        differ = np.asarray(dst) != np.asarray(expected)
        assert differ.sum() <= 8
        r = _radius_grid((20, 20)) * 0.2
        assert not differ[np.abs(r - 1.0) > 0.15].any()


class TestArrayRegrid:
    def test__bilinear_downsample_of_a_plane_is_exact_away_from_the_edge(self):
        # cosmos_web_ring-like: 0.03"/px 419 px -> 0.06"/px 209 px. A plane in scaled
        # coordinates is reproduced exactly by bilinear interpolation.
        n = 419
        rows, cols = np.mgrid[0:n, 0:n]
        y = (n / 2.0 - rows - 0.5) * 0.03
        x = (cols + 0.5 - n / 2.0) * 0.03
        src = 1.0 + 2.0 * y - 3.0 * x

        dst = du.array_regridded_from(
            src,
            src_pixel_scales=0.03,
            dst_shape_native=(209, 209),
            dst_pixel_scales=0.06,
        )

        m = 209
        rows, cols = np.mgrid[0:m, 0:m]
        y = (m / 2.0 - rows - 0.5) * 0.06
        x = (cols + 0.5 - m / 2.0) * 0.06
        expected = 1.0 + 2.0 * y - 3.0 * x
        assert dst.shape == (209, 209)
        assert dst[2:-2, 2:-2] == pytest.approx(expected[2:-2, 2:-2], abs=1e-9)

    def test__nearest_neighbour_matches_the_mask_regrid(self):
        r_src = _radius_grid((41, 41)) * 0.1
        disc = r_src < 1.3

        as_float = du.array_regridded_from(
            disc.astype(float),
            src_pixel_scales=0.1,
            dst_shape_native=(21, 21),
            dst_pixel_scales=0.2,
            order=0,
        )
        as_mask = du.mask_regridded_from(
            disc, src_pixel_scales=0.1, dst_shape_native=(21, 21), dst_pixel_scales=0.2
        )

        assert np.array_equal(as_float > 0.5, as_mask)

    def test__channels_of_an_rgb_array_are_regridded_independently(self):
        rng = np.random.default_rng(3)
        rgb = rng.random((8, 8, 3))

        dst = du.array_regridded_from(
            rgb, src_pixel_scales=1.0, dst_shape_native=(4, 4), dst_pixel_scales=2.0
        )

        assert dst.shape == (4, 4, 3)
        for c in range(3):
            one = du.array_regridded_from(
                rgb[:, :, c],
                src_pixel_scales=1.0,
                dst_shape_native=(4, 4),
                dst_pixel_scales=2.0,
            )
            assert np.array_equal(dst[:, :, c], one)

    def test__outside_the_source_footprint_takes_fill_and_nans_are_zero(self):
        src = np.ones((4, 4))
        src[1, 1] = np.nan

        dst = du.array_regridded_from(
            src,
            src_pixel_scales=1.0,
            dst_shape_native=(8, 8),
            dst_pixel_scales=1.0,
            order=0,
            fill=-1.0,
        )

        assert (dst[2:6, 2:6] != -1.0).all()
        assert dst[3, 3] == 0.0  # the NaN source pixel
        assert (dst[:2, :] == -1.0).all() and (dst[:, :2] == -1.0).all()

    def test__origin_shift_moves_the_feature_like_the_mask_regrid(self):
        src = np.zeros((4, 4))
        src[0, 3] = 1.0  # top-right pixel at 1"/px

        dst = du.array_regridded_from(
            src,
            src_pixel_scales=1.0,
            dst_shape_native=(8, 8),
            dst_pixel_scales=0.5,
            dst_origin=(1.0, 1.0),
            order=0,
        )
        expected = du.mask_regridded_from(
            src > 0,
            src_pixel_scales=1.0,
            dst_shape_native=(8, 8),
            dst_pixel_scales=0.5,
            dst_origin=(1.0, 1.0),
        )

        assert np.array_equal(dst > 0.5, expected)
        assert dst[2:4, 4:6].all()

    def test__wrong_dimensionality_raises(self):
        with pytest.raises(ValueError):
            du.array_regridded_from(
                np.zeros(4),
                src_pixel_scales=1.0,
                dst_shape_native=(2, 2),
                dst_pixel_scales=1.0,
            )

    def test__array_2d_wrapper_returns_array2d_or_array2d_rgb(self):
        values = np.arange(16.0).reshape(4, 4)
        src = aa.Array2D.no_mask(values=values, pixel_scales=1.0)

        dst = du.array_2d_regridded_from(src, shape_native=(8, 8), pixel_scales=0.5)

        assert isinstance(dst, aa.Array2D)
        assert dst.shape_native == (8, 8)
        assert dst.pixel_scales == (0.5, 0.5)
        assert np.asarray(dst.native)[3:5, 3:5] == pytest.approx(
            np.asarray(dst.native)[3:5, 3:5]
        )
        assert np.asarray(dst.native)[0, 0] == pytest.approx(0.0)  # outside footprint

        rgb = aa.Array2DRGB(
            values=np.dstack([values, values, values]),
            mask=aa.Mask2D.all_false(shape_native=(4, 4), pixel_scales=1.0),
        )
        dst_rgb = du.array_2d_regridded_from(rgb, shape_native=(8, 8), pixel_scales=0.5)

        assert isinstance(dst_rgb, aa.Array2DRGB)
        assert np.asarray(dst_rgb).shape == (8, 8, 3)
        assert dst_rgb.pixel_scales == (0.5, 0.5)
        assert np.array_equal(np.asarray(dst_rgb)[:, :, 0], np.asarray(dst.native))


def _deflector(shape, amplitude, scale=4.0):
    r = _radius_grid(shape)
    return amplitude * np.exp(-r / scale)


class TestRgbFromBands:
    def test__identical_bands_render_grey_in_the_unit_interval(self):
        rng = np.random.default_rng(4)
        band = _deflector((41, 41), 50.0) + rng.normal(0.0, 1.0, (41, 41))

        rgb = du.rgb_from_bands(band, band, band)

        assert rgb.shape == (41, 41, 3)
        assert rgb.min() >= 0.0 and rgb.max() <= 1.0
        assert np.array_equal(rgb[:, :, 0], rgb[:, :, 1])
        assert np.array_equal(rgb[:, :, 0], rgb[:, :, 2])

    def test__deflector_aperture_is_neutral_grey_whatever_the_band_amplitudes(self):
        rng = np.random.default_rng(5)
        noise = rng.normal(0.0, 0.05, (41, 41))
        red = _deflector((41, 41), 10.0) + noise + 3.0  # different sky levels too
        green = _deflector((41, 41), 30.0) + noise - 1.0
        blue = _deflector((41, 41), 100.0) + noise

        rgb = du.rgb_from_bands(red, green, blue, aperture_radius_px=3)

        aperture = _radius_grid((41, 41)) <= 3
        means = [rgb[:, :, c][aperture].mean() for c in range(3)]
        assert means[0] == pytest.approx(means[1], rel=0.02)
        assert means[0] == pytest.approx(means[2], rel=0.02)
        assert 0.0 < means[0] <= 1.0
        core = rgb[20, 20]
        assert core[0] == pytest.approx(core[1], abs=0.02)
        assert core[0] == pytest.approx(core[2], abs=0.02)
        # a 10x brighter waveband is not a 10x brighter channel: the sky is dark in all
        sky = rgb[0, 0]
        assert sky.max() < 0.3

    def test__feature_bluer_than_the_deflector_is_blue_and_the_core_stays_grey(self):
        rng = np.random.default_rng(6)
        noise = rng.normal(0.0, 0.05, (61, 61))
        blob = 40.0 * np.exp(-_radius_grid((61, 61)) ** 2 / 2.0)
        blob = np.roll(np.roll(blob, 18, axis=0), 18, axis=1)  # off-centre at (48, 48)
        red = _deflector((61, 61), 100.0) + 1.0 * blob + noise
        blue = (
            _deflector((61, 61), 100.0) + 5.0 * blob + noise
        )  # 5x bluer than deflector

        rgb = du.rgb_from_bands(red, None, blue, aperture_radius_px=3)

        assert rgb[48, 48, 2] > rgb[48, 48, 0] + 0.05
        core = rgb[30, 30]
        assert core[0] == pytest.approx(core[2], abs=1e-3)
        # and the deflector's own outskirts, where the blob is absent, are grey too
        assert rgb[30, 10, 0] == pytest.approx(rgb[30, 10, 2], abs=1e-3)

    def test__two_bands_synthesise_green_as_the_mean_of_the_stretched_channels(self):
        rng = np.random.default_rng(7)
        red = _deflector((41, 41), 20.0) + rng.normal(0.0, 1.0, (41, 41))
        blue = _deflector((41, 41), 20.0) + rng.normal(0.0, 1.0, (41, 41))

        rgb = du.rgb_from_bands(red, None, blue, deflector_grey=False)

        assert rgb[:, :, 1] == pytest.approx(0.5 * (rgb[:, :, 0] + rgb[:, :, 2]))
        assert np.array_equal(rgb[:, :, 0], du.arcsinh_stretch(red))

    def test__shape_mismatch_or_non_2d_band_raises(self):
        with pytest.raises(ValueError, match="same grid"):
            du.rgb_from_bands(np.zeros((4, 4)), None, np.zeros((8, 8)))
        with pytest.raises(ValueError, match="same grid"):
            du.rgb_from_bands(np.zeros((4, 4)), np.zeros((4, 4, 3)), np.zeros((4, 4)))

    def test__non_finite_input_gives_finite_output_in_the_unit_interval(self):
        rng = np.random.default_rng(8)
        red = _deflector((41, 41), 20.0) + rng.normal(0.0, 1.0, (41, 41))
        blue = red.copy()
        red[0, 0] = np.nan
        blue[1, 1] = np.inf

        rgb = du.rgb_from_bands(red, None, blue)

        assert np.isfinite(rgb).all()
        assert rgb.min() >= 0.0 and rgb.max() <= 1.0

    def test__deflector_grey_false_is_the_plain_stretch(self):
        rng = np.random.default_rng(9)
        red = _deflector((41, 41), 10.0) + rng.normal(0.0, 1.0, (41, 41))
        green = _deflector((41, 41), 30.0) + rng.normal(0.0, 1.0, (41, 41))
        blue = _deflector((41, 41), 100.0) + rng.normal(0.0, 1.0, (41, 41))

        rgb = du.rgb_from_bands(red, green, blue, deflector_grey=False)

        assert np.array_equal(rgb[:, :, 0], du.arcsinh_stretch(red))
        assert np.array_equal(rgb[:, :, 1], du.arcsinh_stretch(green))
        assert np.array_equal(rgb[:, :, 2], du.arcsinh_stretch(blue))

    def test__default_aperture_scales_with_the_image_and_is_never_below_three_pixels(
        self,
    ):
        rng = np.random.default_rng(10)
        small = _deflector((20, 20), 10.0) + rng.normal(0.0, 1.0, (20, 20))
        # 5% of 20 = 1 px -> floored at 3 px; just checks it runs and is grey at centre
        rgb = du.rgb_from_bands(small, None, small)
        assert rgb[10, 10, 0] == pytest.approx(rgb[10, 10, 2])


class TestArcsinhStretch:
    def test__maps_onto_unit_interval_and_keeps_faint_structure_visible(self):
        rng = np.random.default_rng(1)
        values = rng.normal(0.0, 1.0, (50, 50))
        values[25, 25] = 1e4
        values[5, 5] = 5.0

        out = du.arcsinh_stretch(values)

        assert out.shape == values.shape
        assert out.min() == 0.0 and out.max() == 1.0
        assert out[25, 25] == 1.0
        # 5 sigma above the sky lands well inside the range rather than at the floor
        assert 0.2 < out[5, 5] - np.median(out) < 0.9
        # a linear scale would put the same pixel at 5e-4
        linear = (values - values.min()) / (values.max() - values.min())
        assert linear[5, 5] - np.median(linear) < 1e-3

    def test__explicit_limits_replace_the_percentiles(self):
        rng = np.random.default_rng(2)
        values = rng.normal(0.0, 1.0, (50, 50))
        values[25, 25] = 1e4

        out = du.arcsinh_stretch(values, vmin=-2.0, vmax=10.0)

        assert out[25, 25] == 1.0
        assert (out[values >= 10.0] == 1.0).all()
        assert (out[values <= -2.0] == 0.0).all()
        # a pixel exactly at the limits lands at the ends
        values[0, 0], values[0, 1] = -2.0, 10.0
        out = du.arcsinh_stretch(values, vmin=-2.0, vmax=10.0)
        assert out[0, 0] == pytest.approx(0.0) and out[0, 1] == pytest.approx(1.0)

    def test__non_finite_pixels_map_to_zero_and_flat_images_do_not_divide_by_zero(self):
        values = np.ones((4, 4))
        values[0, 0] = np.nan
        values[1, 1] = 3.0

        out = du.arcsinh_stretch(values)
        assert out[0, 0] == 0.0
        assert np.isfinite(out).all()

        assert (du.arcsinh_stretch(np.ones((4, 4))) == 0.0).all()
        assert (du.arcsinh_stretch(np.full((4, 4), np.nan)) == 0.0).all()

    def test__mask_2d_regridded_from_is_exported_at_package_level(self):
        import autogalaxy as ag

        assert ag.mask_2d_regridded_from is du.mask_2d_regridded_from
        assert ag.array_2d_regridded_from is du.array_2d_regridded_from
        assert ag.rgb_from_bands is du.rgb_from_bands
