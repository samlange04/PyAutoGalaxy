"""
Display-side helpers for the mask-drawing GUIs.

Everything here is a finding aid for the person drawing a mask, never a data product: the
`Scribbler` reads a mask back from brush positions, so none of these transforms can change
what a given stroke masks.

`mask_regridded_from` / `mask_2d_regridded_from` transfer a mask between two uniform grids
of different pixel scale or size (e.g. two wavebands of the same object), so a mask drawn
on one can seed the next; `array_regridded_from` / `array_2d_regridded_from` do the same
for an image (bilinear), so several wavebands can be brought onto one grid and combined
into an RGB composite with `rgb_from_bands`. Their long-term home is `autoarray`; they
live here for now because the GUI is their only caller.
"""

from typing import List, Optional, Sequence, Tuple

import numpy as np

import autoarray as aa


def radial_median_subtract(
    array_native: np.ndarray, exclude: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    Subtract the azimuthally-averaged (median) radial profile about the array centre.

    The profile is measured about the centre of the array, so this assumes the lens (or
    galaxy) sits at the array centre; an off-centre galaxy leaves a strong dipole
    residual instead of being removed.

    A smooth, near-circular galaxy is almost entirely a function of radius, while lensed
    arcs, companions and other structure are not; subtracting the per-radius median
    removes the galaxy and leaves that structure standing out, including what is buried
    inside the galaxy's envelope. It is a finding aid, not a fit: real ellipticity leaves a
    quadrupole residual and bright structure biases the median at its own radius.

    Parameters
    ----------
    array_native
        The 2D image.
    exclude
        Boolean array of the same shape; `True` pixels are dropped from the per-radius
        median (but still have the profile subtracted). Use it to keep a known
        contaminant from dragging its radius' median up and stamping a dark annulus
        across the image at that radius.

    Returns
    -------
    The image minus its radial median profile, as a float array of the same shape.
    """
    a = np.asarray(array_native, dtype=float)
    n_y, n_x = a.shape
    yy, xx = np.mgrid[0:n_y, 0:n_x]
    r_bin = np.hypot(yy - (n_y - 1) / 2.0, xx - (n_x - 1) / 2.0).astype(int)
    usable = np.isfinite(a)
    if exclude is not None:
        usable &= ~np.asarray(exclude, dtype=bool)
    profile = np.zeros(r_bin.max() + 1)
    for i in range(profile.size):
        ring = a[(r_bin == i) & usable]
        if ring.size:
            profile[i] = np.median(ring)
    return a - profile[r_bin]


def mask_boundary(mask: np.ndarray) -> np.ndarray:
    """
    The 1-pixel inner boundary of a boolean mask (`mask & ~erosion(mask)`), for outlining
    it over an image. The outline lies on masked pixels; a mask running off the array edge
    is not outlined along the edge itself.
    """
    from scipy.ndimage import binary_erosion

    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return m
    return m & ~binary_erosion(m, np.ones((3, 3), dtype=bool), border_value=1)


def arcsinh_stretch(
    array_native: np.ndarray,
    clip_percentiles: Tuple[float, float] = (0.5, 99.5),
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
) -> np.ndarray:
    """
    Map an image onto [0, 1] through an arcsinh stretch about its median, scaled by a
    robust (median absolute deviation) estimate of the noise.

    arcsinh is linear within about one noise sigma of the median and logarithmic beyond,
    so faint structure near the sky level and a galaxy core thousands of sigma above it
    are both visible at once; a linear min-to-max scale collapses everything onto one
    colour as soon as a single bright pixel is present. The stretched values are then
    normalised between `clip_percentiles` so a handful of extreme pixels cannot set the
    range, unless explicit `vmin` / `vmax` data values are given for either end. Non-finite
    pixels map to 0.

    Parameters
    ----------
    array_native
        The 2D image.
    clip_percentiles
        The (low, high) percentiles of the stretched values mapped to 0 and 1, for
        whichever end has no explicit limit.
    vmin, vmax
        Data values (not percentiles) mapped to 0 and 1, overriding the percentiles.
    """
    a = np.asarray(array_native, dtype=float)
    finite = np.isfinite(a)
    if not finite.any():
        return np.zeros_like(a)
    values = a[finite]
    median = np.median(values)
    sigma = 1.4826 * np.median(np.abs(values - median))
    if not sigma > 0:
        sigma = np.std(values)
    if not sigma > 0:
        return np.zeros_like(a)
    stretched = np.arcsinh((np.where(finite, a, median) - median) / sigma)
    lo, hi = np.percentile(stretched[finite], clip_percentiles)
    if not hi > lo:
        # nearly flat image with a few outliers: the percentiles coincide, so use the
        # full range rather than show nothing
        lo, hi = stretched[finite].min(), stretched[finite].max()
    if vmin is not None:
        lo = np.arcsinh((vmin - median) / sigma)
    if vmax is not None:
        hi = np.arcsinh((vmax - median) / sigma)
    if not hi > lo:
        return np.zeros_like(a)
    out = np.clip((stretched - lo) / (hi - lo), 0.0, 1.0)
    out[~finite] = 0.0
    return out


def composite_panels(
    panels: Sequence[np.ndarray], gap: int = 6, fill: float = np.nan
) -> np.ndarray:
    """
    Lay 2D panels of equal height side by side, separated by `gap` blank columns of value
    `fill`. The inverse of `fold_panels`.

    The gutter defaults to NaN so that `imshow` leaves it unpainted (background colour)
    rather than colouring it as the colour map's lowest value, which would read as the
    left panel's image running on past its own edge.

    Panels may also be RGB, of shape `(n_y, n_x, 3)`. If any panel is RGB the result is
    RGB: every 2D panel is promoted to three equal channels (greyscale) and the gutter is
    `fill` in every channel. Mixing is what the `Scribbler` needs to show a colour
    composite beside a single waveband.
    """
    panels = [np.asarray(p) for p in panels]
    if len(panels) == 1:
        return panels[0]
    rgb = any(p.ndim == 3 for p in panels)
    if rgb:
        panels = [
            p if p.ndim == 3 else np.repeat(p[:, :, None], 3, axis=2) for p in panels
        ]
        gutter = np.full((panels[0].shape[0], gap, 3), fill, dtype=float)
    else:
        gutter = np.full((panels[0].shape[0], gap), fill, dtype=float)
    parts: List[np.ndarray] = []
    for i, p in enumerate(panels):
        if i:
            parts.append(gutter)
        parts.append(p)
    return np.concatenate(parts, axis=1)


def fold_panels(
    scribbled: np.ndarray, n_panels: int, panel_n_x: int, gap: int = 6
) -> Tuple[np.ndarray, List[int]]:
    """
    Fold a boolean array drawn on a `composite_panels` display back onto one panel's grid.

    Every panel shows the same pixels, so a stroke on any of them means the same thing:
    the per-panel slices are OR-ed together.

    Returns
    -------
    The folded (n_y, panel_n_x) boolean array and the number of True pixels per panel.
    """
    scribbled = np.asarray(scribbled, dtype=bool)
    if n_panels <= 1:
        return scribbled, [int(scribbled.sum())]
    step = panel_n_x + gap
    out = np.zeros((scribbled.shape[0], panel_n_x), dtype=bool)
    per_panel = []
    for i in range(n_panels):
        s = scribbled[:, i * step : i * step + panel_n_x]
        per_panel.append(int(s.sum()))
        out |= s
    return out, per_panel


def _dst_to_src_pixel_coords(
    src_shape: Tuple[int, int],
    src_pixel_scales,
    dst_shape_native: Tuple[int, int],
    dst_pixel_scales,
    src_origin: Tuple[float, float] = (0.0, 0.0),
    dst_origin: Tuple[float, float] = (0.0, 0.0),
) -> Tuple[np.ndarray, np.ndarray]:
    """
    The (rows, cols) source pixel coordinates, as floats measured from pixel CENTRES, of
    every destination pixel centre, via scaled (arc-second) coordinates.

    Row 0 is the most positive y (autoarray's native convention), column 0 the most
    negative x. A value of exactly `k` is the centre of source pixel `k`; `k + 0.5` is its
    edge. Shared by the nearest-neighbour mask regrid and the interpolating array regrid.
    """
    src_ps = aa.util.geometry.convert_pixel_scales_2d(pixel_scales=src_pixel_scales)
    dst_ps = aa.util.geometry.convert_pixel_scales_2d(pixel_scales=dst_pixel_scales)
    n_y, n_x = (int(dst_shape_native[0]), int(dst_shape_native[1]))

    # Destination pixel centres in scaled coordinates.
    rows_d, cols_d = np.mgrid[0:n_y, 0:n_x]
    y = dst_origin[0] + (n_y / 2.0 - rows_d - 0.5) * dst_ps[0]
    x = dst_origin[1] + (cols_d + 0.5 - n_x / 2.0) * dst_ps[1]

    # Measured from the source grid's top / left edges, then shifted by half a pixel so
    # that integer values are pixel centres.
    y_top = src_origin[0] + (src_shape[0] / 2.0) * src_ps[0]
    x_left = src_origin[1] - (src_shape[1] / 2.0) * src_ps[1]
    rows = (y_top - y) / src_ps[0] - 0.5
    cols = (x - x_left) / src_ps[1] - 0.5
    return rows, cols


def mask_regridded_from(
    mask_native: np.ndarray,
    src_pixel_scales,
    dst_shape_native: Tuple[int, int],
    dst_pixel_scales,
    src_origin: Tuple[float, float] = (0.0, 0.0),
    dst_origin: Tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    """
    Transfer a boolean mask from one uniform grid to another by nearest neighbour, so it
    covers the same region in scaled (arc-second) coordinates.

    Each destination pixel centre is converted to scaled coordinates, then to the source
    pixel containing it, whose value is taken. Nearest neighbour is the right resampling
    for a boolean: there is no interpolation across the True / False boundary.

    Destination pixels outside the source footprint are always `False` (unmasked). That
    suits masks of extra emission to remove (e.g. extra-galaxy masks), but NOT a
    fit-region mask (True = excluded from the fit) regridded onto a larger grid: the
    region beyond the source footprint would come back unmasked and enter the fit.

    Parameters
    ----------
    mask_native
        The source boolean mask, in native 2D form.
    src_pixel_scales
        The source grid's (y,x) pixel scales (a float is used for both).
    dst_shape_native
        The (y,x) shape of the destination grid.
    dst_pixel_scales
        The destination grid's (y,x) pixel scales.
    src_origin, dst_origin
        The (y,x) scaled-coordinate origins of the two grids.
    """
    mask_native = np.asarray(mask_native, dtype=bool)
    src_shape = mask_native.shape
    rows, cols = _dst_to_src_pixel_coords(
        src_shape,
        src_pixel_scales,
        dst_shape_native,
        dst_pixel_scales,
        src_origin,
        dst_origin,
    )
    # The source pixel each centre falls in: floored from the pixel edge, so a centre
    # exactly on an edge is assigned consistently.
    rows = np.floor(rows + 0.5).astype(int)
    cols = np.floor(cols + 0.5).astype(int)

    inside = (rows >= 0) & (rows < src_shape[0]) & (cols >= 0) & (cols < src_shape[1])
    out = np.zeros(rows.shape, dtype=bool)
    out[inside] = mask_native[rows[inside], cols[inside]]
    return out


def mask_2d_regridded_from(
    mask: aa.Mask2D,
    shape_native: Tuple[int, int],
    pixel_scales,
    origin: Tuple[float, float] = (0.0, 0.0),
) -> aa.Mask2D:
    """
    `mask_regridded_from` for an `aa.Mask2D`: returns a `Mask2D` on the new grid covering
    the same scaled-coordinate region.

    Pixels outside the source mask's footprint are returned unmasked (`False`), so this
    is suitable for extra-galaxy masks but not for a fit-region mask regridded onto a
    larger grid (see `mask_regridded_from`).
    """
    regridded = mask_regridded_from(
        mask_native=np.asarray(mask),
        src_pixel_scales=mask.pixel_scales,
        dst_shape_native=shape_native,
        dst_pixel_scales=pixel_scales,
        src_origin=mask.origin,
        dst_origin=origin,
    )
    return aa.Mask2D(mask=regridded, pixel_scales=pixel_scales, origin=origin)


def array_regridded_from(
    array_native: np.ndarray,
    src_pixel_scales,
    dst_shape_native: Tuple[int, int],
    dst_pixel_scales,
    src_origin: Tuple[float, float] = (0.0, 0.0),
    dst_origin: Tuple[float, float] = (0.0, 0.0),
    order: int = 1,
    fill: float = 0.0,
) -> np.ndarray:
    """
    Resample an image from one uniform grid to another by interpolation, so it covers the
    same region in scaled (arc-second) coordinates: the data-side counterpart of
    `mask_regridded_from`, for bringing several wavebands onto one grid before combining
    them (see `rgb_from_bands`).

    Each destination pixel centre is converted to scaled coordinates and then to a
    (fractional) source pixel position, where the image is interpolated with
    `scipy.ndimage.map_coordinates`. Bilinear (`order=1`, the default) is right for data;
    `order=0` (nearest) for anything categorical. Destination pixels outside the source
    footprint take `fill`, and non-finite source pixels are treated as 0.

    This is a DISPLAY transform: no flux is conserved and there is no WCS, only pixel
    scales and origins, so two grids are assumed to share their orientation and centre
    convention (as two wavebands cut about one sky position do).

    Parameters
    ----------
    array_native
        The source image, 2D or `(n_y, n_x, n_channels)` (each channel is resampled on
        its own).
    src_pixel_scales
        The source grid's (y,x) pixel scales (a float is used for both).
    dst_shape_native
        The (y,x) shape of the destination grid.
    dst_pixel_scales
        The destination grid's (y,x) pixel scales.
    src_origin, dst_origin
        The (y,x) scaled-coordinate origins of the two grids.
    order
        The spline interpolation order passed to `map_coordinates` (0 = nearest,
        1 = bilinear).
    fill
        The value of destination pixels outside the source footprint.
    """
    from scipy.ndimage import map_coordinates

    a = np.asarray(array_native, dtype=float)
    if a.ndim not in (2, 3):
        raise ValueError(
            f"array_native must be 2D or (n_y, n_x, n_channels), not {a.shape}"
        )
    rows, cols = _dst_to_src_pixel_coords(
        a.shape[:2],
        src_pixel_scales,
        dst_shape_native,
        dst_pixel_scales,
        src_origin,
        dst_origin,
    )
    coords = np.vstack([rows.ravel(), cols.ravel()])

    def _one(channel):
        values = map_coordinates(
            np.nan_to_num(channel), coords, order=order, mode="grid-constant", cval=fill
        )
        return values.reshape(rows.shape)

    if a.ndim == 2:
        return _one(a)
    return np.stack([_one(a[:, :, c]) for c in range(a.shape[2])], axis=2)


def array_2d_regridded_from(
    array,
    shape_native: Tuple[int, int],
    pixel_scales,
    origin: Tuple[float, float] = (0.0, 0.0),
    order: int = 1,
):
    """
    `array_regridded_from` for an `aa.Array2D` (or `aa.Array2DRGB`): returns the image
    resampled onto the new grid, as an `Array2D` with no masked pixels (or an
    `Array2DRGB` for an RGB input), covering the same scaled-coordinate region.
    """
    values = np.asarray(array.native, dtype=float)
    regridded = array_regridded_from(
        array_native=values,
        src_pixel_scales=array.pixel_scales,
        dst_shape_native=shape_native,
        dst_pixel_scales=pixel_scales,
        src_origin=array.origin,
        dst_origin=origin,
        order=order,
    )
    if regridded.ndim == 3:
        mask = aa.Mask2D.all_false(
            shape_native=shape_native, pixel_scales=pixel_scales, origin=origin
        )
        return aa.Array2DRGB(values=regridded, mask=mask)
    return aa.Array2D.no_mask(
        values=regridded, pixel_scales=pixel_scales, origin=origin
    )


def _arcsinh_stretch_shared(
    channels: Sequence[np.ndarray],
    clip_percentiles: Tuple[float, float] = (0.5, 99.5),
) -> List[np.ndarray]:
    """
    `arcsinh_stretch` applied to several images with ONE set of stretch parameters (sky
    level, noise sigma and clip limits, all measured on the pooled pixels), so equal input
    values map to equal outputs in every image. Non-finite pixels map to 0.
    """
    arrays = [np.asarray(c, dtype=float) for c in channels]
    pooled = np.concatenate([a[np.isfinite(a)] for a in arrays])
    if not pooled.size:
        return [np.zeros_like(a) for a in arrays]
    median = np.median(pooled)
    sigma = 1.4826 * np.median(np.abs(pooled - median))
    if not sigma > 0:
        sigma = np.std(pooled)
    if not sigma > 0:
        return [np.zeros_like(a) for a in arrays]
    stretched = [
        np.arcsinh((np.where(np.isfinite(a), a, median) - median) / sigma)
        for a in arrays
    ]
    pooled = np.arcsinh((pooled - median) / sigma)
    lo, hi = np.percentile(pooled, clip_percentiles)
    if not hi > lo:
        lo, hi = pooled.min(), pooled.max()
    if not hi > lo:
        return [np.zeros_like(a) for a in arrays]
    out = []
    for a, st in zip(arrays, stretched):
        o = np.clip((st - lo) / (hi - lo), 0.0, 1.0)
        o[~np.isfinite(a)] = 0.0
        out.append(o)
    return out


def rgb_from_bands(
    red: np.ndarray,
    green: Optional[np.ndarray],
    blue: np.ndarray,
    *,
    deflector_grey: bool = True,
    aperture_radius_px: Optional[int] = None,
    clip_percentiles: Tuple[float, float] = (0.5, 99.5),
) -> np.ndarray:
    """
    Combine two or three wavebands, already on one grid, into an RGB composite in which
    colour means "bluer or redder than the galaxy at the centre".

    **Why this colouring.** When deciding whether a feature near a lens is a contaminant
    or a lensed image, the discriminant is its colour relative to the deflector: the
    multiple images of one source share a colour, and a companion galaxy or foreground
    star usually does not share the deflector's. Raw flux ratios between wavebands are
    not comparable (different units, depths and zero points), so the composite is
    normalised on the deflector itself.

    **How.** With `deflector_grey=True` (the default) each waveband has its sky level
    (median) subtracted and is divided by its mean inside a central aperture, so the
    deflector has unit flux in every waveband; the three are then mapped onto [0, 1]
    through ONE arcsinh stretch (sky level, noise sigma and clip limits measured on the
    pooled pixels), so equal deflector-relative flux gives equal channel values. The
    deflector renders neutral grey, anything bluer than it tints blue and anything redder
    tints red, and the wavebands' units cancel. With `deflector_grey=False` each waveband
    is stretched on its own with `arcsinh_stretch` instead.

    With only two wavebands pass `green=None`: the green channel is the mean of the red
    and blue channels, so a pixel with equal red and blue is exactly grey.

    This is a finding aid for drawing masks, not a calibrated colour image: it assumes
    the deflector sits at the array centre and that the sky is the median pixel.

    Parameters
    ----------
    red, green, blue
        The 2D wavebands (in native form), on the same grid, from the longest to the
        shortest wavelength. Regrid them first with `array_regridded_from` if they are
        not. `green` may be `None`.
    deflector_grey
        Normalise every waveband on the central aperture and share one stretch, as above.
    aperture_radius_px
        The radius in pixels of the central aperture the wavebands are normalised in.
        `None` (the default) uses 5% of the shorter image side, and never less than 3 px.
    clip_percentiles
        The (low, high) percentiles of the stretched values mapped to 0 and 1.

    Returns
    -------
    An `(n_y, n_x, 3)` float array in [0, 1].
    """
    bands = {"red": red, "green": green, "blue": blue}
    arrays = {
        name: np.asarray(b, dtype=float) for name, b in bands.items() if b is not None
    }
    shapes = {name: a.shape for name, a in arrays.items()}
    if (
        any(len(shape) != 2 for shape in shapes.values())
        or len(set(shapes.values())) != 1
    ):
        raise ValueError(
            f"every waveband must be 2D and on the same grid, got shapes {shapes}; "
            "regrid them with array_regridded_from first"
        )
    names = list(arrays.keys())

    if deflector_grey:
        n_y, n_x = next(iter(shapes.values()))
        if aperture_radius_px is None:
            aperture_radius_px = max(3, int(round(0.05 * min(n_y, n_x))))
        yy, xx = np.mgrid[0:n_y, 0:n_x]
        aperture = (
            np.hypot(yy - (n_y - 1) / 2.0, xx - (n_x - 1) / 2.0) <= aperture_radius_px
        )
        normalised = []
        for a in arrays.values():
            finite = np.isfinite(a)
            sky = np.median(a[finite]) if finite.any() else 0.0
            a = a - sky
            inside = aperture & finite
            mean = float(a[inside].mean()) if inside.any() else 0.0
            if mean > 0:
                a = a / mean
            normalised.append(a)
        stretched = dict(
            zip(names, _arcsinh_stretch_shared(normalised, clip_percentiles))
        )
    else:
        stretched = {
            name: arcsinh_stretch(a, clip_percentiles=clip_percentiles)
            for name, a in arrays.items()
        }

    if "green" not in stretched:
        stretched["green"] = 0.5 * (stretched["red"] + stretched["blue"])
    return np.clip(
        np.dstack([stretched["red"], stretched["green"], stretched["blue"]]), 0.0, 1.0
    )
