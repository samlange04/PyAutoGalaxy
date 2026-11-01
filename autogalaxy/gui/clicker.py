import numpy as np

import autoarray as aa

from autogalaxy import exc

# One colour per position set (source 1, 2, ...), each drawn with a black edge so it reads
# on any part of the "jet" display.
SET_COLOURS = [
    "white",
    "magenta",
    "lime",
    "orange",
    "cyan",
    "yellow",
    "red",
    "deepskyblue",
    "pink",
]


class Clicker:
    def __init__(self, image, pixel_scales, search_box_size, in_pixels: bool = False):
        """
        Mark the multiple images of a lensed source by double-clicking them.

        Each double-click snaps to the brightest pixel within `search_box_size` of the click.

        Positions can be marked in several SETS, one per source (for example a double source
        plane, or two distinct sources behind the same lens), because each set's images must
        trace back to their OWN source-plane point. The number keys select the set being
        marked: the window opens on source 1, pressing 2 sends the following clicks to
        source 2, pressing 1 returns to source 1, and so on up to 9. A single-source lens
        never needs a key press, and behaves exactly as before.
        """
        self.image = image

        pixel_scales = aa.util.geometry.convert_pixel_scales_2d(
            pixel_scales=pixel_scales
        )

        self.pixel_scales = pixel_scales
        self.search_box_size = search_box_size

        self.click_sets = [[]]
        self.active_set = 0
        self.in_pixels = in_pixels

        self._fig = None

    @property
    def click_list(self):
        """
        The clicks of the set being marked (source 1 unless a number key was pressed).
        """
        return self.click_sets[self.active_set]

    @property
    def grids(self):
        """
        Every non-empty set as a `Grid2DIrregular`, in set order.
        """
        return [
            aa.Grid2DIrregular(values=clicks) for clicks in self.click_sets if clicks
        ]

    def start(self, data, pixel_scales):
        """
        Open the GUI and block until the window is closed.

        Returns a `Grid2DIrregular` of the clicked positions when one set was marked (the
        original behaviour), or a list of `Grid2DIrregular`, one per source, when more
        than one was.
        """
        from matplotlib import pyplot as plt
        from autoarray.plot.utils import _conf_imshow_origin
        from autogalaxy.util.plot_utils import norm_from

        n_y, n_x = data.shape_native
        hw = int(n_x / 2) * pixel_scales
        ext = [-hw, hw, -hw, hw]
        fig = plt.figure(figsize=(14, 14))
        self._fig = fig
        norm = norm_from(
            array=data, use_log10=True, vmin=1.0e-3, vmax=np.max(data) / 3.0
        )
        plt.imshow(
            data.native, cmap="jet", norm=norm, extent=ext, origin=_conf_imshow_origin()
        )
        if not data.mask.is_all_false:
            grid = data.mask.derive_grid.edge
            plt.scatter(y=grid[:, 0], x=grid[:, 1], c="k", marker="x", s=10)
        plt.colorbar()
        self._update_title()
        cid = fig.canvas.mpl_connect("button_press_event", self.onclick)
        kid = fig.canvas.mpl_connect("key_press_event", self.onkey)
        plt.show()
        fig.canvas.mpl_disconnect(cid)
        fig.canvas.mpl_disconnect(kid)
        plt.close(fig)

        grids = self.grids
        if len(grids) <= 1:
            return grids[0] if grids else aa.Grid2DIrregular(values=self.click_sets[0])
        return grids

    def _update_title(self):
        if self._fig is None:
            return
        colour = SET_COLOURS[self.active_set % len(SET_COLOURS)]
        self._fig.suptitle(
            f"Marking SOURCE {self.active_set + 1} ({colour}): double-click each of its "
            f"images. Keys 1-9 switch source."
        )
        self._fig.canvas.draw_idle()

    def onkey(self, event):
        """
        Number keys 1-9 select the set (source) that following clicks are added to.
        """
        if event.key is None or len(event.key) != 1 or event.key not in "123456789":
            return
        self.active_set = int(event.key) - 1
        while len(self.click_sets) <= self.active_set:
            self.click_sets.append([])
        print(f"Now marking source {self.active_set + 1}")
        self._update_title()

    def onclick(self, event):
        if event.dblclick:
            y_arcsec = (
                np.rint(event.ydata / self.pixel_scales[0]) * self.pixel_scales[0]
            )
            x_arcsec = (
                np.rint(event.xdata / self.pixel_scales[1]) * self.pixel_scales[1]
            )

            y_pixels, x_pixels = self.image.geometry.pixel_coordinates_2d_from(
                scaled_coordinates_2d=(y_arcsec, x_arcsec)
            )

            flux = -np.inf

            for y in range(
                y_pixels - self.search_box_size, y_pixels + self.search_box_size
            ):
                for x in range(
                    x_pixels - self.search_box_size, x_pixels + self.search_box_size
                ):
                    flux_new = self.image.native[y, x]

                    if flux_new > flux:
                        flux = flux_new
                        y_pixels_max = y
                        x_pixels_max = x

                print("clicked on the pixel:", y_pixels, x_pixels)
                print("Max flux pixel:", y_pixels_max, x_pixels_max)

            if self.in_pixels:
                self.click_list.append((y_pixels_max, x_pixels_max))
            else:
                grid_arcsec = self.image.geometry.grid_scaled_2d_from(
                    grid_pixels_2d=aa.Grid2D.no_mask(
                        values=[[[y_pixels_max + 0.5, x_pixels_max + 0.5]]],
                        pixel_scales=self.pixel_scales,
                    )
                )
                y_arcsec = grid_arcsec[0, 0]
                x_arcsec = grid_arcsec[0, 1]

                print("Arc-sec Coordinate", y_arcsec, x_arcsec)

                self.click_list.append((y_arcsec, x_arcsec))

            self._mark(*self.click_list[-1])

    def _mark(self, y, x):
        """
        Draw the latest click in its set's colour, labelled `<source>.<index>`.
        """
        if self._fig is None or self.in_pixels:
            return
        from matplotlib import patheffects

        stroke = [patheffects.withStroke(linewidth=4, foreground="black")]
        colour = SET_COLOURS[self.active_set % len(SET_COLOURS)]
        ax = self._fig.axes[0]
        ax.plot(x, y, "+", color=colour, ms=16, mew=2.5, zorder=5, path_effects=stroke)
        ax.annotate(
            f"{self.active_set + 1}.{len(self.click_list) - 1}",
            (x, y),
            color=colour,
            fontsize=10,
            xytext=(6, 6),
            textcoords="offset points",
            zorder=5,
            path_effects=stroke,
        )
        self._fig.canvas.draw_idle()


def positions_sets_to_json(sets, file_path):
    """
    Write one or more position sets to a .json file.

    One set is written exactly as `output_to_json(obj=Grid2DIrregular(...))` always wrote
    it, so a one-set file is identical to a file written before position sets existed and
    every existing reader still reads it. Two or more sets are written as a list of
    `Grid2DIrregular` (the `dictable` list type), which `from_json` returns as a list.

    Parameters
    ----------
    sets
        A `Grid2DIrregular`, or a list of them (or of lists of (y, x) coordinates), one per
        source.
    file_path
        The .json file written.
    """
    from autonerves.dictable import output_to_json

    if isinstance(sets, aa.Grid2DIrregular):
        sets = [sets]
    grids = [
        aa.Grid2DIrregular(values=np.asarray(s, dtype=float).reshape(-1, 2))
        for s in sets
    ] or [aa.Grid2DIrregular(values=np.zeros((0, 2)))]

    output_to_json(obj=grids[0] if len(grids) == 1 else grids, file_path=file_path)


def positions_sets_from_json(file_path):
    """
    Read position sets from a .json file as a list of `Grid2DIrregular`, one per source.

    A file holding a single `Grid2DIrregular` (every positions file written before position
    sets existed, and every one-set file since) is returned as a one-element list, so
    callers never have to check which kind of file they were given.
    """
    from autonerves.dictable import from_json

    obj = from_json(file_path=file_path)
    return list(obj) if isinstance(obj, list) else [obj]
