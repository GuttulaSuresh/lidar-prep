"""File formats round-trip, bad files are refused cleanly, and the local server's API works."""

import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

import lidar_prep as app
from lidar_prep import cloudio
from lidar_prep.scene import generate_scan


@pytest.fixture(scope="module")
def scan():
    return generate_scan(seed=5)


@pytest.mark.parametrize("ext", [".pcd", ".ply", ".bin", ".xyz", ".csv"])
def test_write_then_read_round_trip(tmp_path, scan, ext):
    path = tmp_path / f"cloud{ext}"
    cloudio.write_file(path, scan.points, scan.intensity)
    pts, inten = cloudio.read_file(path)
    tol = 1e-3 if ext in (".xyz", ".csv") else 1e-6  # text keeps 3 decimals
    assert pts.shape == scan.points.shape
    assert np.allclose(pts, scan.points, atol=tol)
    assert np.allclose(inten, scan.intensity, atol=tol)


def test_ascii_pcd_and_ply_and_npy(tmp_path, scan):
    p = scan.points[:500]
    pcd = ("VERSION 0.7\nFIELDS x y z intensity\nSIZE 4 4 4 4\nTYPE F F F F\nCOUNT 1 1 1 1\n"
           f"WIDTH {len(p)}\nHEIGHT 1\nPOINTS {len(p)}\nDATA ascii\n"
           + "\n".join(f"{a:.4f} {b:.4f} {c:.4f} 40" for a, b, c in p))
    pts, inten = cloudio.read_bytes(pcd.encode(), "a.pcd")
    assert np.allclose(pts, p, atol=1e-3) and np.allclose(inten, 40 / 255, atol=1e-6)

    ply = (f"ply\nformat ascii 1.0\nelement vertex {len(p)}\nproperty float x\nproperty float y\nproperty float z\n"
           "element face 0\nproperty list uchar int vertex_indices\nend_header\n"
           + "\n".join(f"{a:.4f} {b:.4f} {c:.4f}" for a, b, c in p))
    pts, inten = cloudio.read_bytes(ply.encode(), "a.ply")
    assert np.allclose(pts, p, atol=1e-3) and np.allclose(inten, 0.5)

    np.save(tmp_path / "a.npy", p)
    pts, _ = cloudio.read_file(tmp_path / "a.npy")
    assert np.allclose(pts, p)


@pytest.mark.parametrize("name,data,msg", [
    ("x.pkl", b"\x80\x04", "pickle"),
    ("x.gz", b"\x1f\x8b", "pickle"),
    ("x.las", b"LASF", "unsupported"),
    ("x.bin", b"\x00" * 15, "multiple of 16"),
    ("x.pcd", b"VERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\nWIDTH 2\nHEIGHT 1\nPOINTS 2\nDATA binary_compressed\n", "not supported"),
    ("x.csv", b"1,2\n3,4\n", "3 columns"),
    ("x.npy", b"not numpy", "could not read"),
])
def test_bad_files_are_refused(name, data, msg):
    with pytest.raises(cloudio.CloudFormatError, match=msg):
        cloudio.read_bytes(data, name)


@pytest.fixture(scope="module")
def server():
    httpd = app.make_server(0)
    port = httpd.server_address[1]
    app.Handler.allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{port}"
    httpd.shutdown()


def _get(url, headers=None):
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers or {})) as r:
        return r.status, json.loads(r.read())


def test_api_lists_and_runs_scenarios(server):
    code, j = _get(server + "/api/scenarios")
    assert code == 200 and {s["id"] for s in j["scenarios"]} >= {"street", "rain", "low-res"}
    code, d = _get(server + "/api/run?scenario=rain")
    assert code == 200 and d["source"].startswith("Rain") and len(d["stages"]) == 5


def test_api_upload_runs_pipeline(server, tmp_path, scan):
    path = tmp_path / "rec.pcd"
    cloudio.write_file(path, scan.points - np.array([0, 0, 1.8], dtype=np.float32), scan.intensity)
    req = urllib.request.Request(server + "/api/upload?name=rec.pcd&level=1", data=path.read_bytes(), method="POST")
    with urllib.request.urlopen(req) as r:
        d = json.loads(r.read())
    assert d["source"] == "Uploaded rec.pcd"
    assert len(d["boxes"]) >= 10  # level=1 put the ground back at z=0, so the crop kept it


def test_api_upload_rejects_bad_file(server):
    req = urllib.request.Request(server + "/api/upload?name=evil.pkl", data=b"\x80\x04", method="POST")
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(req)
    assert e.value.code == 400 and "pickle" in json.loads(e.value.read())["error"]


def test_api_refuses_foreign_host_header(server):
    with pytest.raises(urllib.error.HTTPError) as e:
        _get(server + "/api/scenarios", headers={"Host": "evil.example:80"})
    assert e.value.code == 403


def test_sample_names_cannot_escape_samples_dir():
    with pytest.raises(KeyError):
        app.scenario_cloud("sample:../../pyproject.toml")
