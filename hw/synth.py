"""Synthesize and place-and-route the front end for a Lattice ECP5, open source only.

    uv run --extra hw python hw/synth.py

1. Yosys (synth_ecp5) maps the design to ECP5 cells and reports resource use.
2. nextpnr-ecp5 places and routes it on an LFE5U-85F in the CABGA381 package
   (the chip on the ULX3S 85F board) and reports the maximum clock frequency.

For the timing run the inputs get one extra register stage, so nextpnr has a
register-to-register path to time instead of pin-to-register paths. Pins are left
unconstrained, so this is a logic-speed estimate, not a board-level result.

Writes everything to hw/build/. No vendor tools or licences: Yosys and nextpnr run
from the YoWASP WebAssembly wheels.
"""

import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from amaranth import Elaboratable, Module, Signal
from amaranth.back import rtlil, verilog

sys.path.insert(0, str(Path(__file__).resolve().parent))
import frontend as HW  # noqa: E402
from frontend import COORD, FrontEnd  # noqa: E402

BUILD = Path(__file__).resolve().parent / "build"
REPORT = Path(__file__).resolve().parents[1] / "viewer" / "hw.json"
SIM_POINTS = 2000
BIN = Path(sys.executable).parent


class Timed(Elaboratable):
    """FrontEnd with registered inputs, used only to measure fmax."""

    def __init__(self):
        self.x, self.y, self.z = Signal(COORD), Signal(COORD), Signal(COORD)
        self.valid_in = Signal()
        self.core = FrontEnd()

    def ports(self):
        c = self.core
        return [self.x, self.y, self.z, self.valid_in, c.keep, c.kx, c.ky, c.kz, c.valid_out]

    def elaborate(self, platform):
        m = Module()
        m.submodules.core = c = self.core
        m.d.sync += [c.x.eq(self.x), c.y.eq(self.y), c.z.eq(self.z), c.valid_in.eq(self.valid_in)]
        return m


def run(cmd: list[str], log_name: str) -> str:
    proc = subprocess.run(cmd, cwd=BUILD, capture_output=True, text=True)
    log = proc.stdout + proc.stderr
    (BUILD / log_name).write_text(log)
    if proc.returncode != 0:
        print(log[-3000:])
        raise SystemExit(proc.returncode)
    return log


def simulate_check(n: int = SIM_POINTS) -> dict:
    """Run the Amaranth simulation on n scan points and count mismatches vs the Python reference."""
    from amaranth.sim import Simulator

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from lidar_prep.scene import generate_scan

    pts = HW.to_cm(generate_scan().points[:: max(1, 71953 // n)][:n])
    dut = FrontEnd()
    sim = Simulator(dut)
    sim.add_clock(1e-8)
    got = []

    async def bench(ctx):
        for x, y, z in pts:
            ctx.set(dut.x, int(x)); ctx.set(dut.y, int(y)); ctx.set(dut.z, int(z)); ctx.set(dut.valid_in, 1)
            await ctx.tick()
            got.append((ctx.get(dut.keep), ctx.get(dut.kx), ctx.get(dut.ky), ctx.get(dut.kz)))

    sim.add_testbench(bench)
    sim.run()
    got = np.array(got, dtype=np.int64)
    ref = np.column_stack([[HW.crop_ref(*p) for p in pts], np.floor_divide(pts, HW.VOXEL_CM)])
    return {"points": int(len(pts)), "mismatches": int((got != ref).any(axis=1).sum())}


def _count(stat: str, cell: str) -> int:
    m = re.search(rf"^\s+(\d+)\s+(?:[\d.]+\s+)?{cell}\s*$", stat, flags=re.M)
    return int(m.group(1)) if m else 0


def main() -> None:
    BUILD.mkdir(exist_ok=True)
    dut = FrontEnd()
    (BUILD / "frontend.il").write_text(rtlil.convert(dut, name="frontend", ports=dut.ports()))
    dut = FrontEnd()
    (BUILD / "frontend.v").write_text(verilog.convert(dut, name="frontend", ports=dut.ports()))
    timed = Timed()
    (BUILD / "timed.il").write_text(rtlil.convert(timed, name="timed", ports=timed.ports()))

    yosys = str(BIN / "yowasp-yosys")
    run([yosys, "-p", "read_rtlil frontend.il; synth_ecp5 -top frontend; tee -o stat.txt stat"], "synth.log")
    stat = (BUILD / "stat.txt").read_text()
    print("ECP5 resource use for FrontEnd (crop + 3 voxel keys, 1 point/clock):")
    for line in stat.splitlines():
        if re.search(r"\b(LUT4|TRELLIS_FF|MULT18X18D|CCU2C|PFUMX)\b", line) and "$" not in line:
            print("  " + line.strip())

    run([yosys, "-q", "-p", "read_rtlil timed.il; synth_ecp5 -top timed -json timed.json"], "synth_timed.log")
    pnr = run([str(BIN / "yowasp-nextpnr-ecp5"), "--85k", "--package", "CABGA381", "--json", "timed.json",
               "--textcfg", "timed.config", "--lpf-allow-unconstrained", "--freq", "90", "--timing-allow-fail"], "pnr.log")
    fmax = re.findall(r"Max frequency for clock\s+'[^']*':\s+([\d.]+) MHz", pnr)
    mhz = float(fmax[-1]) if fmax else None
    if mhz:
        print(f"nextpnr fmax on LFE5U-85F: {mhz:.1f} MHz -> {mhz:.0f} M points/s at 1 point per clock")
    else:
        print("nextpnr reported no fmax; see hw/build/pnr.log")
    util = re.search(r"TRELLIS_COMB:\s+(\d+)/\s*(\d+)", pnr)

    sim = simulate_check()
    print(f"simulation: {sim['points']} points, {sim['mismatches']} mismatches vs Python reference")

    report = {
        "design": "crop + 15 cm voxel index, 1 point per clock, 1-cycle latency",
        "target": "Lattice ECP5 LFE5U-85F (CABGA381)",
        "tools": "Amaranth HDL, Yosys synth_ecp5, nextpnr-ecp5 (all open source)",
        "lut4": _count(stat, "LUT4"), "ff": _count(stat, "TRELLIS_FF"), "carry": _count(stat, "CCU2C"),
        "dsp": _count(stat, "MULT18X18D"), "dsp_total": 156,
        "logic_cells": int(util.group(1)) if util else None, "logic_total": int(util.group(2)) if util else None,
        "fmax_mhz": mhz, "pnr_target_mhz": 90,
        "sim_points": sim["points"], "sim_mismatches": sim["mismatches"],
        "generated": time.strftime("%Y-%m-%d %H:%M"),
        "note": "Pins unconstrained and inputs registered: a logic-speed estimate, not a board result.",
    }
    REPORT.write_text(json.dumps(report, indent=1))
    print(f"wrote {REPORT}; logs in {BUILD}")


if __name__ == "__main__":
    main()
