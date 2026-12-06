"""Tests for the sector maths in scan_monitor (no ROS needed)."""
import math
from types import SimpleNamespace

from baybot_tools.scan_monitor import sector_minimum


def fake_scan(ranges_by_degree):
    """A 360-sample scan from -180 to +179 degrees, 5 m everywhere except the given angles."""
    ranges = [5.0] * 360
    for deg, dist in ranges_by_degree.items():
        ranges[deg + 180] = dist
    return SimpleNamespace(ranges=ranges, angle_min=math.radians(-180),
                           angle_increment=math.radians(1), range_min=0.12, range_max=8.0)


def test_each_sector_sees_its_own_obstacle():
    scan = fake_scan({0: 0.5, 90: 0.6, -90: 0.7, 179: 0.8})
    assert sector_minimum(scan, 0, 20) == 0.5
    assert sector_minimum(scan, 90, 30) == 0.6
    assert sector_minimum(scan, -90, 30) == 0.7
    assert sector_minimum(scan, 180, 30) == 0.8   # wraps round +/-180


def test_invalid_readings_are_ignored():
    scan = fake_scan({0: 0.05, 5: float('inf'), 10: float('nan')})
    assert sector_minimum(scan, 0, 20) == 5.0