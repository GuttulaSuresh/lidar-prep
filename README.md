# lidar-prep

A small, fully local lidar point-cloud preprocessing demo built only from open-source tools, open data and published papers. It casts a synthetic forward-facing lidar scan of a street (or loads a real frame from the open PandaSet dataset), runs the standard preprocessing chain, times every stage, and shows the result in a browser 3D viewer. The first two stages also exist as open-source FPGA hardware, simulated bit-exact against the Python version and placed and routed with an open toolchain.

The question it's built to answer: **which preprocessing stages belong in hardware, and which belong on a CPU?**

> Personal project, made on my own time with my own equipment. It uses no employer or former-employer data, code, documents, tools or hardware, and it isn't affiliated with or endorsed by any company.

## Screenshots & demo

The browser viewer runs locally on a synthetic 64-beam street scan (71,953 points). Click a stage, or press keys 1–4, to step through the pipeline.

| 1 Raw | 2 Voxels |
|---|---|
| ![Raw point cloud after crop, with the FPGA hardware panel](docs/media/viewer-raw.png) | ![Cloud after the 15 cm voxel filter](docs/media/viewer-voxels.png) |
| **3 Ground** | **4 Clusters** |
| ![Ground plane removed by RANSAC](docs/media/viewer-ground.png) | ![Objects clustered and boxed](docs/media/viewer-clusters.png) |

**Demo video** (50 s, silent): how lidar sees a street, and how far a camera's depth guesses drift with distance. [Watch `docs/media/demo.mp4`](docs/media/demo.mp4)

[![Demo preview: how a self-driving car sees a street](docs/media/demo-preview.gif)](docs/media/demo.mp4)

## Pipeline

| # | Stage | What it does | Source |
|---|---|---|---|
| 1 | **crop** | Keep the region in front of the vehicle: 0.5–80 m ahead, ±15 m wide, −1 to 5 m high. | — |
| 2 | **voxel** | Replace every point inside a 15 cm cube with the cube's centroid. | Voxel-grid filter, PCL [3] |
| 3 | **ground** | RANSAC plane fit, limited to near-horizontal planes, 10 cm inlier band. | RANSAC [1] |
| 4 | **cluster** | Euclidean clustering of everything that isn't ground, 0.6 m radius. | DBSCAN [2] |
| 5 | **boxes** | Axis-aligned box per cluster with a rough size-based class guess. | — |

The synthetic scene is made by casting 76,800 rays (1200 × 64, 120° wide) from a sensor 1.8 m above the road against boxes for cars, people, poles and walls, using the slab ray-box test [4]. Then it adds 2 cm range noise, 3% dropout and stray returns. Every point keeps the id of what it hit, so the tests can grade each stage against ground truth.

## Results (synthetic seed 7, Intel i9 laptop, NumPy + scikit-learn, single run)

| Stage | ms | Points in | Points out | Best-fit hardware class |
|---|---:|---:|---:|---|
| crop | 2.1 | 71,953 | 69,434 | streaming logic (FPGA) |
| voxel | 95.4 | 69,434 | 23,822 | streaming logic (FPGA) |
| ground | 42.0 | 23,822 | 14,230 | parallel accelerator (FPGA / DSP / GPU) |
| cluster | 142.0 | 14,230 | 24 clusters | CPU |
| boxes | 2.5 | 24 | 20 boxes | CPU |
| **total** | **284.1** | | | |

Timings vary run to run; `lidar-prep build` prints a fresh table. A lidar spinning at 10 Hz gives 100 ms per frame for everything, so this chain on one CPU core already misses the frame budget before any tracking or planning runs.

Ground-truth checks (`tests/`): ground recall 99.9%, object points wrongly removed as ground 3.4%, and every car, truck, person and pole with ≥20 points lands mostly in one cluster.

## Why each stage maps where it does

This is a judgment from the shape of the work, not a vendor benchmark.

- **crop and voxel** are per-point and regular: compare, quantize, hash, accumulate. That's streaming work that FPGA logic can do at sensor line rate, before the data reaches main memory. `hw/` proves the first half of it (see below).

- **ground** scores many plane hypotheses against the same points. That's wide, parallel multiply-accumulate, the kind of work FPGAs, DSPs and GPUs are good at. Learned and adaptive ground segmenters such as Patchwork++ [5] push this further.

- **cluster and boxes** do irregular neighbour searches with data-dependent memory access and branchy per-object logic. CPUs handle that best.

## Open-source hardware (`hw/`)

`hw/frontend.py` is the crop test plus the 15 cm voxel index, written in [Amaranth HDL](https://amaranth-lang.org) (Python). One point goes in per clock as signed 16-bit centimetres, and one clock later it comes out with `keep` and its voxel index.

Dividing by 15 would need a divider circuit. Instead it adds a bias and multiplies by a fixed reciprocal, `floor(v/15) = ((v + 15·2185) · 69906 >> 20) − 2185`. The tests check that this is exact for all 65,536 possible inputs. It costs one 17×17 multiply per axis, which is a single DSP block.

| Check | Result |
|---|---|
| Simulation vs Python reference (~9,000 scan points + 12 edge cases) | bit-exact, 0 mismatches |
| Yosys `synth_ecp5`, Lattice ECP5 | 26 LUT4 · 85 carry cells · 41 flip-flops · 3 of 156 DSP multipliers |
| nextpnr-ecp5, LFE5U-85F CABGA381 | **93.3 MHz**, so about 93 million points per second at one point per clock |

That's far more than one sensor produces. A 64-beam spinning lidar is in the low millions of points per second, so one small open FPGA could run this front end for many sensors at once. The clock figure uses unconstrained pins and registered inputs, so it's a logic-speed estimate, not a board result. Only the per-point voxel index is in hardware; the hash-and-average step needs on-chip memory and is the next piece.

The whole flow is open source and installs with pip: Amaranth, Yosys and nextpnr run as WebAssembly wheels ([YoWASP](https://yowasp.org)). No vendor IDE or licence is involved.

## Real data: PandaSet

[PandaSet](https://github.com/scaleapi/pandaset-devkit) [6] is CC BY 4.0, so commercial use is allowed with attribution. Download it from the official page (free sign-up), then:

```bash
uv sync --extra pandaset
uv run lidar-prep build --pandaset /path/to/pandaset/001 --frame 0   # forward lidar (default)
uv run lidar-prep build --pandaset /path/to/pandaset/001 --sensor 0  # 360° lidar
```

PandaSet stores points in world coordinates with one sensor pose per frame. The loader moves the sensor to the origin and rotates so the direction of travel (worked out from the change in pose between frames) is +x. It then shifts the ground to z ≈ 0. That avoids depending on the sensor's own axis convention.

The loader is tested on a fixture written in PandaSet's documented format (`tests/test_pandaset.py`). It hasn't been run on a real download yet.

**Security note:** PandaSet frames are Python pickle files, and loading a pickle runs code. Only load files from the official source.

## Test scenarios and your own files

The viewer's **Test scenario** menu re-runs the whole pipeline in the local server:

| Scenario | What changes | What it shows (seed 7) |
|---|---|---|
| Synthetic street | 64-beam, 2 cm noise | 20 boxes, ~250 ms |
| Other layout | seed 21 | same scene shape, different jitter |
| Rain | 12% dropout, 4,000 stray returns | 28 boxes: stray returns become fake objects |
| Low-cost 32-beam | 32 × 600 rays | 68 ms, but more boxes end up as unknown `object` |
| Cheap ranging | 8 cm range noise | 26 boxes: noisy surfaces split into extra clusters |
| `samples/street.*` | the street saved as .pcd/.ply/.bin/.csv, sensor at z = 0 | tests the file path end to end |

**Upload point cloud…** (or drag a file onto the view) sends a file to the local server, which runs the pipeline and returns the result. Supported: `.pcd` (ascii/binary), `.ply` (ascii/binary little-endian), `.bin` (KITTI-style float32 x y z i), `.xyz/.txt/.csv`, `.npy`. Pickle files are refused. **Level ground** shifts z so the ground near the sensor sits at 0, since recorded files usually put the sensor at the origin. The pipeline assumes x is forward.

The same works from the command line: `uv run lidar-prep build --file my_scan.pcd`.

The server listens only on 127.0.0.1 and refuses requests whose Host header isn't `127.0.0.1` or `localhost`, so a web page can't reach it through DNS rebinding. Uploads cap at 300 MB / 5 million points.

## Hardware panel

The right-hand panel reads `viewer/hw.json`, which `hw/synth.py` writes: clock speed, resource use, a bit-exact simulation check, and for the current frame, CPU crop + voxel time next to the FPGA's crop + voxel-index time (points ÷ clock). The FPGA side doesn't average voxels, so the comparison is shown as a guide, not a like-for-like benchmark.

## Camera video → point cloud ("pseudo-lidar")

Three commands turn a dashcam clip into point clouds the pipeline can run on. This follows the pseudo-lidar idea [7]: treat a camera depth map as if a lidar had measured it.

```bash
uv sync --all-extras
uv run --all-extras lidar-prep test-video                      # synthetic dashcam clip + exact depth (optional)
uv run --all-extras lidar-prep frames video/test/dashcam.mp4 --fps 2
uv run --all-extras lidar-prep depth  video/frames/dashcam --gt video/test
uv run --all-extras lidar-prep lift   video/frames/dashcam --camera video/test/camera.json --gt video/test
```

For your own video, leave out `--gt` and give `lift` the camera's horizontal field of view and its height above the road: `--hfov 90 --height 1.4`.

1. **frames:** OpenCV reads the video and saves PNGs at a steady rate.
2. **depth:** Depth Anything V2 Small [8] (Apache-2.0) runs as ONNX on the CPU, about 1.6 s per 640×360 frame on an Intel i9. Download the model first; the URL and checksum are in `src/lidar_prep/depth.py`. The model only knows depth up to an unknown scale and offset.
3. **lift:** fixes that scale with no ground truth, from the camera height and the flat road just ahead (RANSAC fit on the lower middle of the image). Then every pixel becomes a 3D point, written as `.ply`. The clouds show up in the viewer under **Camera video → pseudo-lidar**.

**How good is it?** On the synthetic clip, scored against the true depth (≤ 80 m):

| | Error (AbsRel) |
|---|---:|
| 0–10 m | 3.0% |
| 10–20 m | 15% |
| 20–40 m | 20% |
| 40–80 m | 30% |
| all pixels | 8.8% (88.5% within 25%) |

Running the same detection pipeline on both sensors, for the 11 road objects (cars, people, poles) both can see within 40 m:

| | Found | Within 22 m | Beyond 24 m |
|---|---:|---:|---:|
| Lidar scan | 9 / 11 | 6 / 6 | 3 / 5 |
| Camera pseudo-lidar | 5 / 11 | 5 / 6 | 0 / 5 |

The camera works up close and loses objects with distance, because its depth error grows with range while lidar measures range directly. This is the friendliest possible case for the camera: a flat road, a level camera at a known height, no motion blur, no glare. Real footage will do worse.

## Run it

```bash
uv sync --all-extras
uv run lidar-prep build              # synthetic scan -> viewer/data.json
uv run lidar-prep samples            # regenerate samples/street.*
uv run lidar-prep serve              # http://127.0.0.1:4180/
uv run pytest -q                     # pipeline, PandaSet loader, hardware simulation
uv run --extra hw python hw/synth.py # ECP5 synthesis + place and route -> viewer/hw.json
```

Viewer keys: `1` raw · `2` voxels · `3` ground split · `4` clusters. Drag to orbit, scroll to zoom, right-drag to pan. Everything runs offline: the server binds to 127.0.0.1 and the viewer loads nothing from the internet.

## Limits

- Walls break into several clusters where parked cars shadow them. Real scans do the same.

- Small, distant people sometimes end up as `object` instead of `person`. The class guess is size-only.

- The FPGA numbers come from synthesis and place-and-route, not from a physical board. See `hw/BOARDS.md` for the bring-up path.

## References

1. M. A. Fischler and R. C. Bolles, "Random Sample Consensus: A Paradigm for Model Fitting with Applications to Image Analysis and Automated Cartography," *Communications of the ACM*, 24(6):381–395, 1981.
2. M. Ester, H.-P. Kriegel, J. Sander and X. Xu, "A Density-Based Algorithm for Discovering Clusters in Large Spatial Databases with Noise," *Proc. KDD-96*, pp. 226–231, 1996.
3. R. B. Rusu and S. Cousins, "3D is here: Point Cloud Library (PCL)," *IEEE ICRA*, 2011.
4. A. Williams, S. Barrus, R. K. Morley and P. Shirley, "An Efficient and Robust Ray-Box Intersection Algorithm," *Journal of Graphics Tools*, 10(1):49–54, 2005.
5. S. Lee, H. Lim and H. Myung, "Patchwork++: Fast and Robust Ground Segmentation Solving Partial Under-Segmentation Using 3D Point Cloud," *IEEE/RSJ IROS*, pp. 13276–13283, 2022. arXiv:2207.11919.
6. P. Xiao et al., "PandaSet: Advanced Sensor Suite Dataset for Autonomous Driving," *IEEE ITSC*, 2021. arXiv:2112.12610.
7. Y. Wang, W.-L. Chao, D. Garg, B. Hariharan, M. Campbell and K. Q. Weinberger, "Pseudo-LiDAR from Visual Depth Estimation: Bridging the Gap in 3D Object Detection for Autonomous Driving," *IEEE/CVF CVPR*, 2019.
8. L. Yang, B. Kang, Z. Huang, Z. Zhao, X. Xu, J. Feng and H. Zhao, "Depth Anything V2," *NeurIPS*, 2024. arXiv:2406.09414.

## Licence

MIT for the code (see LICENSE). Not included and under their own licences: PandaSet data (CC BY 4.0) and the Depth Anything V2 Small model weights (Apache-2.0), which you download separately.

The demo video in `docs/media/` contains third-party photos under their own licences, which the MIT licence doesn't cover:

- Daniel L. Lu, "Ouster OS1-64 lidar point cloud of intersection of Folsom and Dore St, San Francisco", [CC BY 4.0](https://commons.wikimedia.org/wiki/File:Ouster_OS1-64_lidar_point_cloud_of_intersection_of_Folsom_and_Dore_St%2C_San_Francisco.png)
- Retired electrician, "Moscow, Yandex self-driving Hyundai Sonata, Aug 2025 roof unit 02", [CC0](https://commons.wikimedia.org/wiki/File:Moscow%2C_Yandex_self-driving_Hyundai_Sonata%2C_Aug_2025_roof_unit_02.jpg)
- Popolon, "Sipeed.Tang nano 4K.FPGA", [CC BY-SA 4.0](https://commons.wikimedia.org/wiki/File:Sipeed.Tang_nano_4K.FPGA.jpg)

Everything else in the video (synthetic street, dashcam drive, depth maps, point clouds, numbers) was made with this project. The viewer screenshots are this project's own output.
