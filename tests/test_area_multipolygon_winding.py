import pytest
from shapely.geometry import MultiPolygon, Polygon, mapping

from georisk.area import AreaError, parse_geometry


def _sq(x, y, s, ccw=True):
    pts = [(x, y), (x + s, y), (x + s, y + s), (x, y + s)]
    return Polygon(pts if ccw else pts[::-1])


def test_multipolygon_mixed_winding_area_not_cancelled():
    # two 0.3 deg squares (~1100 km2 each, ~2200 total) with opposite winding: signed areas used to cancel to 0
    geom = mapping(MultiPolygon([_sq(0, 0, 0.3), _sq(1, 0, 0.3, ccw=False)]))
    with pytest.raises(AreaError):
        parse_geometry(geom)  # true area is above MAX_AREA_KM2
