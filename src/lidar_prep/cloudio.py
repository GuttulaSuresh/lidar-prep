"""Read and write point clouds in common open formats, using NumPy only (no pickle).

Supported, by file extension:

    .bin   KITTI-style raw scan: float32 x, y, z, intensity per point
    .pcd   Point Cloud Library format, DATA ascii or binary (not binary_compressed)
    .ply   ascii or binary_little_endian, reads the vertex element
    .xyz / .txt / .csv   one point per line: x y z [intensity], spaces or commas
    .npy   NumPy array shaped (N, 3) or (N, 4)

Every reader returns (points float32 (N, 3), intensity float32 (N,) in 0..1).
Pickle-based formats are refused on purpose: loading a pickle runs code.
"""

import io
from pathlib import Path

import numpy as np

EXTENSIONS = (".bin", ".pcd", ".ply", ".xyz", ".txt", ".csv", ".npy")
INTENSITY_NAMES = ("intensity", "i", "reflectance", "scalar_intensity", "remission")
MAX_POINTS = 5_000_000

_PLY_TYPES = {
    "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1",
    "short": "i2", "int16": "i2", "ushort": "u2", "uint16": "u2",
    "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
    "float": "f4", "float32": "f4", "double": "f8", "float64": "f8",
}
_PCD_TYPES = {("F", 4): "f4", ("F", 8): "f8", ("I", 1): "i1", ("I", 2): "i2", ("I", 4): "i4",
              ("U", 1): "u1", ("U", 2): "u2", ("U", 4): "u4", ("I", 8): "i8", ("U", 8): "u8"}


class CloudFormatError(ValueError):
    pass


def _normalize_intensity(i: np.ndarray | None, n: int) -> np.ndarray:
    if i is None or len(i) == 0:
        return np.full(n, 0.5, dtype=np.float32)
    i = np.nan_to_num(i.astype(np.float64))
    top = float(i.max()) if len(i) else 1.0
    if top > 1.0:
        i = i / (255.0 if top <= 255.0 else top)
    return np.clip(i, 0, 1).astype(np.float32)


def _finish(xyz: np.ndarray, inten: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    good = np.isfinite(xyz).all(axis=1)
    if inten is not None:
        inten = np.asarray(inten)[good]
    xyz = xyz[good]
    if len(xyz) == 0:
        raise CloudFormatError("no valid points in file")
    if len(xyz) > MAX_POINTS:
        raise CloudFormatError(f"{len(xyz):,} points is over the {MAX_POINTS:,} limit")
    return xyz.astype(np.float32), _normalize_intensity(inten, len(xyz))


def _from_struct(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    names = arr.dtype.names or ()
    if not all(k in names for k in ("x", "y", "z")):
        raise CloudFormatError(f"file has no x/y/z fields (found {', '.join(names)})")
    xyz = np.stack([arr["x"], arr["y"], arr["z"]], axis=1)
    inten = next((arr[k] for k in INTENSITY_NAMES if k in names), None)
    return _finish(xyz, inten)


def _read_bin(data: bytes):
    if len(data) % 16:
        raise CloudFormatError(".bin size is not a multiple of 16 bytes (expected float32 x, y, z, intensity)")
    a = np.frombuffer(data, dtype="<f4").reshape(-1, 4)
    return _finish(a[:, :3], a[:, 3])


def _read_pcd(data: bytes):
    header, pos = {}, 0
    while True:
        end = data.find(b"\n", pos)
        if end < 0:
            raise CloudFormatError("PCD header has no DATA line")
        line = data[pos:end].decode("ascii", "replace").strip()
        pos = end + 1
        if not line or line.startswith("#"):
            continue
        key, _, rest = line.partition(" ")
        header[key.upper()] = rest.split()
        if key.upper() == "DATA":
            break
    fields = header.get("FIELDS", [])
    sizes = [int(s) for s in header.get("SIZE", [])]
    types = header.get("TYPE", [])
    counts = [int(c) for c in header.get("COUNT", ["1"] * len(fields))]
    n = int(header.get("POINTS", [0])[0]) or int(header["WIDTH"][0]) * int(header.get("HEIGHT", ["1"])[0])
    mode = header["DATA"][0].lower()
    if not (len(fields) == len(sizes) == len(types) == len(counts)):
        raise CloudFormatError("PCD FIELDS/SIZE/TYPE/COUNT lengths differ")
    dtype = []
    for f, s, t, c in zip(fields, sizes, types, counts):
        base = _PCD_TYPES.get((t.upper(), s))
        if base is None:
            raise CloudFormatError(f"unsupported PCD field type {t}{s}")
        name = f if f != "_" else f"_pad{len(dtype)}"
        dtype.append((name, "<" + base, (c,)) if c > 1 else (name, "<" + base))
    dtype = np.dtype(dtype)
    if mode == "ascii":
        rows = np.loadtxt(io.BytesIO(data[pos:]), ndmin=2)
        flat_names = [f for f, c in zip(fields, counts) for _ in range(c)]
        cols = {name: rows[:, k] for k, name in enumerate(flat_names) if name in ("x", "y", "z", *INTENSITY_NAMES)}
        if not all(k in cols for k in ("x", "y", "z")):
            raise CloudFormatError("PCD has no x/y/z fields")
        inten = next((cols[k] for k in INTENSITY_NAMES if k in cols), None)
        return _finish(np.stack([cols["x"], cols["y"], cols["z"]], axis=1), inten)
    if mode == "binary":
        need = dtype.itemsize * n
        if len(data) - pos < need:
            raise CloudFormatError("PCD binary data is shorter than the header says")
        return _from_struct(np.frombuffer(data, dtype=dtype, count=n, offset=pos))
    raise CloudFormatError(f"PCD DATA {mode} is not supported (use ascii or binary)")


def _read_ply(data: bytes):
    if not data.startswith(b"ply"):
        raise CloudFormatError("not a PLY file")
    end = data.find(b"end_header")
    if end < 0:
        raise CloudFormatError("PLY has no end_header")
    body = data.index(b"\n", end) + 1
    lines = data[:end].decode("ascii", "replace").splitlines()
    fmt, n, props, in_vertex, seen_vertex = None, 0, [], False, False
    for line in lines:
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "format":
            fmt = parts[1]
        elif parts[0] == "element":
            in_vertex = parts[1] == "vertex"
            if in_vertex:
                n, seen_vertex = int(parts[2]), True
            elif not seen_vertex:
                raise CloudFormatError("PLY elements before vertex are not supported")
        elif parts[0] == "property" and in_vertex:
            if parts[1] == "list":
                raise CloudFormatError("PLY list properties on vertices are not supported")
            props.append((parts[2], _PLY_TYPES.get(parts[1])))
    if any(t is None for _, t in props):
        raise CloudFormatError("unsupported PLY property type")
    if fmt == "ascii":
        rows = np.loadtxt(io.BytesIO(data[body:]), ndmin=2, max_rows=n)
        arr = np.zeros(len(rows), dtype=[(k, "f8") for k, _ in props])
        for j, (k, _) in enumerate(props):
            arr[k] = rows[:, j]
        return _from_struct(arr)
    if fmt == "binary_little_endian":
        dtype = np.dtype([(k, "<" + t) for k, t in props])
        if len(data) - body < dtype.itemsize * n:
            raise CloudFormatError("PLY binary data is shorter than the header says")
        return _from_struct(np.frombuffer(data, dtype=dtype, count=n, offset=body))
    raise CloudFormatError(f"PLY format {fmt} is not supported")


def _read_text(data: bytes):
    text = data.decode("utf-8", "replace").replace(",", " ")
    rows = np.loadtxt(io.StringIO(text), ndmin=2, comments=("#", "//"))
    if rows.shape[1] < 3:
        raise CloudFormatError("text cloud needs at least 3 columns (x y z)")
    return _finish(rows[:, :3], rows[:, 3] if rows.shape[1] > 3 else None)


def _read_npy(data: bytes):
    a = np.load(io.BytesIO(data), allow_pickle=False)
    if a.ndim != 2 or a.shape[1] < 3:
        raise CloudFormatError(".npy must be shaped (N, 3) or (N, 4)")
    return _finish(a[:, :3], a[:, 3] if a.shape[1] > 3 else None)


def read_bytes(data: bytes, filename: str) -> tuple[np.ndarray, np.ndarray]:
    ext = Path(filename).suffix.lower()
    if ext in (".pkl", ".gz", ".pickle"):
        raise CloudFormatError("pickle files are refused (they can run code); load PandaSet with the CLI instead")
    readers = {".bin": _read_bin, ".pcd": _read_pcd, ".ply": _read_ply, ".npy": _read_npy,
               ".xyz": _read_text, ".txt": _read_text, ".csv": _read_text}
    if ext not in readers:
        raise CloudFormatError(f"unsupported file type '{ext}' (use {', '.join(EXTENSIONS)})")
    try:
        return readers[ext](data)
    except CloudFormatError:
        raise
    except Exception as e:  # malformed numbers, truncated files
        raise CloudFormatError(f"could not read {ext} file: {e}") from e


def read_file(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    p = Path(path)
    return read_bytes(p.read_bytes(), p.name)


def write_file(path: str | Path, points: np.ndarray, intensity: np.ndarray) -> None:
    """Write a cloud as .bin, .pcd (binary), .ply (binary) or .xyz, chosen by extension."""
    p = Path(path)
    pts = np.asarray(points, dtype=np.float32)
    inten = np.asarray(intensity, dtype=np.float32)
    ext = p.suffix.lower()
    if ext == ".bin":
        np.column_stack([pts, inten]).astype("<f4").tofile(p)
    elif ext == ".pcd":
        head = (f"# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\nFIELDS x y z intensity\n"
                f"SIZE 4 4 4 4\nTYPE F F F F\nCOUNT 1 1 1 1\nWIDTH {len(pts)}\nHEIGHT 1\n"
                f"VIEWPOINT 0 0 0 1 0 0 0\nPOINTS {len(pts)}\nDATA binary\n")
        p.write_bytes(head.encode() + np.column_stack([pts, inten]).astype("<f4").tobytes())
    elif ext == ".ply":
        head = (f"ply\nformat binary_little_endian 1.0\nelement vertex {len(pts)}\n"
                "property float x\nproperty float y\nproperty float z\nproperty float intensity\nend_header\n")
        p.write_bytes(head.encode() + np.column_stack([pts, inten]).astype("<f4").tobytes())
    elif ext in (".xyz", ".txt", ".csv"):
        sep = "," if ext == ".csv" else " "
        np.savetxt(p, np.column_stack([pts, inten]), fmt="%.3f", delimiter=sep)
    else:
        raise CloudFormatError(f"cannot write '{ext}'")
