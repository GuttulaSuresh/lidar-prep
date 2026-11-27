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

import re
import subprocess
import sys
from pathlib import Path

from amaranth import Elaboratable, Module, Signal
from amaranth.back import rtlil, verilog

sys.path.insert(0, str(Path(__file__).resolve().parent))
from frontend import COORD, FrontEnd  # noqa: E402

BUILD = Path(__file__).resolve().parent / "build"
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
    print("ECP5 resource use for FrontEnd (crop + 3 voxel keys, 1 point/clock):")
    for line in (BUILD / "stat.txt").read_text().splitlines():
        if re.search(r"\b(LUT4|TRELLIS_FF|MULT18X18D|CCU2C|PFUMX)\b", line) and "$" not in line:
            print("  " + line.strip())

    run([yosys, "-q", "-p", "read_rtlil timed.il; synth_ecp5 -top timed -json timed.json"], "synth_timed.log")
    pnr = run([str(BIN / "yowasp-nextpnr-ecp5"), "--85k", "--package", "CABGA381", "--json", "timed.json",
               "--textcfg", "timed.config", "--lpf-allow-unconstrained", "--freq", "90", "--timing-allow-fail"], "pnr.log")
    fmax = re.findall(r"Max frequency for clock\s+'[^']*':\s+([\d.]+) MHz", pnr)
    if fmax:
        mhz = float(fmax[-1])
        print(f"nextpnr fmax on LFE5U-85F: {mhz:.1f} MHz -> {mhz:.0f} M points/s at 1 point per clock")
    else:
        print("nextpnr reported no fmax; see hw/build/pnr.log")
    print(f"logs: {BUILD}")


if __name__ == "__main__":
    main()
