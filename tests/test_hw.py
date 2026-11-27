"""Simulate the Amaranth front end and check it bit-for-bit against the Python references."""

import sys
from pathlib import Path

import numpy as np
import pytest

amaranth = pytest.importorskip("amaranth")
from amaranth.sim import Simulator

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hw"))
import frontend as HW  # noqa: E402

from lidar_prep import pipeline as P  # noqa: E402
from lidar_prep.scene import generate_scan  # noqa: E402


def test_key_formula_is_exact_for_every_int16():
    v = np.arange(-32768, 32768, dtype=np.int64)
    got = (((v + HW.BIAS) * HW.R) >> HW.S) - HW.K
    assert np.array_equal(got, np.floor_divide(v, HW.VOXEL_CM))


def _simulate(points_cm: np.ndarray):
    dut = HW.FrontEnd()
    sim = Simulator(dut)
    sim.add_clock(1e-8)
    out = []

    async def bench(ctx):
        for x, y, z in points_cm:
            ctx.set(dut.x, int(x))
            ctx.set(dut.y, int(y))
            ctx.set(dut.z, int(z))
            ctx.set(dut.valid_in, 1)
            await ctx.tick()
            out.append((ctx.get(dut.keep), ctx.get(dut.kx), ctx.get(dut.ky), ctx.get(dut.kz)))

    sim.add_testbench(bench)
    sim.run()
    return np.array(out, dtype=np.int64)


@pytest.fixture(scope="module")
def sim_result():
    scan = generate_scan()
    # Every 8th point keeps the Python simulator to a few seconds; plus edge cases.
    pts_cm = HW.to_cm(scan.points[::8])
    edges = np.array([
        [HW.X_MIN, 0, 0], [HW.X_MIN - 1, 0, 0], [HW.X_MAX, 0, 0], [HW.X_MAX + 1, 0, 0],
        [100, HW.Y_MIN, 0], [100, HW.Y_MIN - 1, 0], [100, HW.Y_MAX, HW.Z_MAX], [100, 0, HW.Z_MAX + 1],
        [-32768, -32768, -32768], [32767, 32767, 32767], [-15, -1, 0], [14, 15, -16],
    ])
    pts_cm = np.vstack([pts_cm, edges])
    return scan, pts_cm, _simulate(pts_cm)


def test_crop_matches_reference_bit_exact(sim_result):
    _, pts_cm, out = sim_result
    ref = np.array([HW.crop_ref(*p) for p in pts_cm])
    assert np.array_equal(out[:, 0], ref)


def test_voxel_keys_match_reference_bit_exact(sim_result):
    _, pts_cm, out = sim_result
    ref = np.floor_divide(pts_cm, HW.VOXEL_CM)
    assert np.array_equal(out[:, 1:], ref)


def test_fixed_point_crop_agrees_with_float_pipeline(sim_result):
    scan, pts_cm, out = sim_result
    n = len(scan.points[::8])
    float_keep = P.crop_mask(scan.points[::8])
    disagree = int((out[:n, 0].astype(bool) != float_keep).sum())
    # Centimetre rounding can only flip points within 5 mm of a crop face.
    assert disagree <= max(3, n // 1000), disagree
