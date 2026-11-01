"""
Headless tests of the `Clicker` GUI's position sets (one per source) and their .json I/O.

No window is opened: the callbacks are driven directly with synthetic events.
"""

from types import SimpleNamespace

import numpy as np

import autoarray as aa
import autogalaxy as ag


def _clicker():
    values = np.zeros((20, 20))
    values[4, 15] = 10.0  # a bright pixel for the first click to snap to
    values[15, 4] = 8.0
    values[10, 10] = 5.0
    image = aa.Array2D.no_mask(values=values, pixel_scales=0.1)
    return ag.Clicker(image=image.native, pixel_scales=0.1, search_box_size=2)


def _click(clicker, y, x):
    clicker.onclick(SimpleNamespace(dblclick=True, ydata=y, xdata=x))


def _key(clicker, key):
    clicker.onkey(SimpleNamespace(key=key))


def test__one_set_by_default__click_list_is_source_1():
    clicker = _clicker()

    _click(clicker, 0.55, 0.45)

    assert len(clicker.click_sets) == 1
    assert clicker.click_list is clicker.click_sets[0]
    assert len(clicker.grids) == 1
    assert clicker.grids[0].shape == (1, 2)


def test__number_keys_switch_the_set_clicks_go_to():
    clicker = _clicker()

    _click(clicker, 0.55, 0.45)
    _key(clicker, "2")
    _click(clicker, -0.55, -0.55)
    _key(clicker, "1")
    _click(clicker, 0.05, 0.05)

    assert [len(s) for s in clicker.click_sets] == [2, 1]
    assert clicker.active_set == 0


def test__non_digit_keys_are_ignored__empty_sets_are_dropped_from_grids():
    clicker = _clicker()

    _key(clicker, "a")
    _key(clicker, "shift")
    assert clicker.active_set == 0

    _click(clicker, 0.55, 0.45)
    _key(clicker, "4")  # source 4 opened but never clicked

    assert len(clicker.click_sets) == 4
    assert len(clicker.grids) == 1


def test__positions_sets_json__one_set_is_written_in_the_original_format(tmp_path):
    grid = aa.Grid2DIrregular(values=[(1.0, 0.5), (-0.5, 0.25)])

    old = tmp_path / "old.json"
    ag.output_to_json(obj=grid, file_path=old)

    new = tmp_path / "new.json"
    ag.positions_sets_to_json(sets=[grid], file_path=new)

    assert old.read_text() == new.read_text()

    sets = ag.positions_sets_from_json(file_path=old)
    assert len(sets) == 1
    assert np.allclose(np.asarray(sets[0]), np.asarray(grid))


def test__positions_sets_json__several_sets_round_trip(tmp_path):
    sets = [[(1.0, 0.5), (-0.5, 0.25)], [(0.3, 1.1)]]

    path = tmp_path / "sets.json"
    ag.positions_sets_to_json(sets=sets, file_path=path)

    back = ag.positions_sets_from_json(file_path=path)
    assert len(back) == 2
    assert np.allclose(np.asarray(back[0]), sets[0])
    assert np.allclose(np.asarray(back[1]), sets[1])


def test__positions_sets_json__empty_set_round_trips_as_one_empty_set(tmp_path):
    path = tmp_path / "empty.json"
    ag.positions_sets_to_json(sets=[[]], file_path=path)

    back = ag.positions_sets_from_json(file_path=path)
    assert len(back) == 1
    assert np.asarray(back[0]).size == 0
