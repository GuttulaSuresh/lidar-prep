# Running the front end on a real board (open toolchain)

Everything up to place-and-route already runs on a laptop with `uv run --extra hw python hw/synth.py`. A board adds the last two steps: pin constraints, then loading the bitstream.

## Boards with a fully open toolchain (Lattice ECP5)

Prices were checked 2026-11-27 and conflict across listings. Confirm on the store before buying.

| Board | FPGA | Price seen | Notes |
|---|---|---|---|
| **ULX3S 85F** (Radiona) | LFE5U-85F, CABGA381 | $155–$235 on Crowd Supply listings | Same chip `synth.py` targets. Open-source hardware; still sold via Crowd Supply and Mouser per a 2026 project update. |
| ULX3S 45F / 12F | LFE5U-45F / 12F | $135 / $115 (Crowd Supply) | 12F has fewer DSPs; the front end uses only 3. |
| OrangeCrab 25F | LFE5U-25F | ~$119 at launch; discontinued by 1BitSquared, distributor stock varies | Feather size. Buy only if a distributor still has stock. |

The 12F is enough for this design. The 85F leaves room for the voxel hash-and-average memory and a ground-fit accelerator later.

## Flow, all open source

1. **Amaranth** (`hw/frontend.py`) → RTLIL
2. **Yosys** `synth_ecp5` → netlist JSON (already done in `synth.py`)
3. **nextpnr-ecp5** with the board's `.lpf` pin file, in place of `--lpf-allow-unconstrained`
4. **ecppack** (Project Trellis) → bitstream
5. **openFPGALoader** `-b ulx3s design.bit` → load over USB

Steps 1–3 install with pip (YoWASP wheels). For steps 4–5, check that `yowasp-trellis`/`ecppack` and `openFPGALoader` install cleanly on your OS before ordering a board; I haven't verified them on this Mac.

## What a board demo would show

Stream a recorded scan from the laptop to the board over UART or USB, run crop and voxel index on the FPGA, stream the results back, and compare them bit-for-bit with `crop_ref`/`key_ref`. Same test as `tests/test_hw.py`, on real silicon.

## Sources

- ULX3S: https://www.crowdsupply.com/radiona/ulx3s
- OrangeCrab (discontinued notice): https://1bitsquared.com/products/orangecrab
- nextpnr-ecp5 (YoWASP): https://pypi.org/project/yowasp-nextpnr-ecp5
- Amaranth install: https://amaranth-lang.org/docs/amaranth/latest/install.html
