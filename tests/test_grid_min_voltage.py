import numpy as np
import pytest

from georisk import grid


def test_distance_to_grid_ignores_sub_100kv_lines():
    # documented as "distance to the nearest line of 100 kV or more"
    line = np.array([[0.0, 0.05], [0.01, 0.05]])
    g = grid.features_from_lines(0.0, 0.0, [(69.0, line)])
    assert g.dist_km == grid.RADIUS_KM


def test_sub_100kv_lines_do_not_count_toward_nearby_lines_or_max_voltage():
    low = np.array([[0.0, 0.05], [0.01, 0.05]])
    high = np.array([[0.0, 0.06], [0.01, 0.06]])
    g = grid.features_from_lines(0.0, 0.0, [(69.0, low), (115.0, high)])
    assert g.dist_km == pytest.approx(6.67, abs=0.1)
    assert g.n_lines_10km == 1.0
    assert g.max_kv_10km == 115.0
