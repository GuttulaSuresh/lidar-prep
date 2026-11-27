"""Open-source hardware model of the pipeline's streaming front end, in Amaranth HDL.

One point per clock goes in as signed 16-bit centimetres (x, y, z). One clock later
two things come out:

* ``keep``: the point is inside the crop box (same bounds as pipeline.crop).
* ``kx, ky, kz``: its 15 cm voxel index, floor(coord_cm / 15), per axis.

Dividing by 15 in hardware would need a divider. Instead we add a bias so the value
is never negative, multiply by a fixed reciprocal and shift:

    floor(v / 15) = ((v + 15*K) * R >> S) - K,   R = ceil(2**S / 15)

That is exact for every signed 16-bit input (checked exhaustively in the tests) and
costs one 17x17 multiply per axis, which fits a single FPGA DSP block.

The Python functions ``*_ref`` are the bit-exact software references the
simulation is checked against.
"""

from amaranth import Elaboratable, Module, Signal, signed, unsigned

# Crop box in centimetres (matches pipeline.crop defaults: x 0.5..80 m, y ±15 m, z -1..5 m).
X_MIN, X_MAX = 50, 8000
Y_MIN, Y_MAX = -1500, 1500
Z_MIN, Z_MAX = -100, 500

VOXEL_CM = 15
S = 20
R = -(-(1 << S) // VOXEL_CM)  # ceil(2**20 / 15) = 69906
K = -(-32768 // VOXEL_CM)  # 2185, so v + 15*K >= 0 for every int16
BIAS = VOXEL_CM * K  # 32775

COORD = signed(16)
KEY = signed(13)  # floor(±32768 / 15) = -2185..2184 fits in 13 signed bits


def to_cm(metres):
    """Float metres -> int16 centimetres, the hardware input format."""
    import numpy as np

    return np.clip(np.round(np.asarray(metres, dtype=np.float64) * 100), -32768, 32767).astype(np.int64)


def crop_ref(x: int, y: int, z: int) -> int:
    return int(X_MIN <= x <= X_MAX and Y_MIN <= y <= Y_MAX and Z_MIN <= z <= Z_MAX)


def key_ref(v: int) -> int:
    return (((v + BIAS) * R) >> S) - K


class VoxelKey(Elaboratable):
    """Combinational floor(v / 15) for one signed 16-bit coordinate."""

    def __init__(self):
        self.v = Signal(COORD)
        self.k = Signal(KEY)

    def elaborate(self, platform):
        m = Module()
        u = Signal(unsigned(17))  # v + BIAS, always 0..65542
        prod = Signal(unsigned(34))
        m.d.comb += [
            u.eq(self.v + BIAS),
            prod.eq(u * R),
            self.k.eq((prod >> S) - K),
        ]
        return m


class FrontEnd(Elaboratable):
    """Crop test + voxel keys for one point per clock, registered output (1-cycle latency)."""

    def __init__(self):
        self.x = Signal(COORD)
        self.y = Signal(COORD)
        self.z = Signal(COORD)
        self.valid_in = Signal()

        self.keep = Signal()
        self.kx = Signal(KEY)
        self.ky = Signal(KEY)
        self.kz = Signal(KEY)
        self.valid_out = Signal()

    def ports(self):
        return [self.x, self.y, self.z, self.valid_in, self.keep, self.kx, self.ky, self.kz, self.valid_out]

    def elaborate(self, platform):
        m = Module()
        m.submodules.kx = kx = VoxelKey()
        m.submodules.ky = ky = VoxelKey()
        m.submodules.kz = kz = VoxelKey()
        inside = Signal()
        m.d.comb += [
            kx.v.eq(self.x),
            ky.v.eq(self.y),
            kz.v.eq(self.z),
            inside.eq(
                (self.x >= X_MIN) & (self.x <= X_MAX)
                & (self.y >= Y_MIN) & (self.y <= Y_MAX)
                & (self.z >= Z_MIN) & (self.z <= Z_MAX)
            ),
        ]
        m.d.sync += [
            self.keep.eq(inside),
            self.kx.eq(kx.k),
            self.ky.eq(ky.k),
            self.kz.eq(kz.k),
            self.valid_out.eq(self.valid_in),
        ]
        return m
