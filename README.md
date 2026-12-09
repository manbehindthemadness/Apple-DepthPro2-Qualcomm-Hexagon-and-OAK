# Apple Depth Pro 2-S on Qualcomm Hexagon and OAK 4

Single-frame Depth Pro 2-S running in FP16 on the Qualcomm Hexagon V73 HTP in a Luxonis OAK 4 D Pro. The release includes two tested SNPE DLCs, their export and build scripts, and a DepthAI live preview and benchmark.

## Models

| DLC input size | Hardware verification |
| --- | --- |
| [320 × 200](models/depthpro2-s-320x200-float-htp.tar.gz) | 50.84 inferences/s in a five-second SNPE throughput loop and 14.99 depth maps/s in the live camera test. |
| [640 × 400](models/depthpro2-s-640x400-float-htp.tar.gz) | 91.33 ms median native inference over 55 timed frames. 9.98 depth maps/s in the live RGB-to-depth test over USB SuperSpeed, with the RGB camera set to 15 FPS. |

The throughput loop, native inference timing, and live camera measurement have different timing boundaries. See the [benchmark notes](benchmarks/README.md) for settings and raw measurements. The model estimates each frame independently. In live testing, the INT8 candidates showed visible depth jitter, so this release uses the FP16 builds.

These archives use Git LFS and include the full Apple model license, the attribution, and a description of the derivative. Check the downloaded archives from the repository root.

```sh
git lfs install
git clone https://github.com/manbehindthemadness/Apple-DepthPro2-Qualcomm-Hexagon-and-OAK.git
cd Apple-DepthPro2-Qualcomm-Hexagon-and-OAK
git lfs pull
sha256sum -c models/SHA256SUMS
mkdir -p work/400p
tar -xzf models/depthpro2-s-640x400-float-htp.tar.gz -C work/400p
```

## Run on an OAK 4

Use a supported OAK 4 RVC4 device with DepthAI 3.13.0. The benchmark setup used PoE for camera power and a direct USB-C SuperSpeed data link. A host with a desktop session is needed for the OpenCV preview.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install "depthai==3.13.0" numpy opencv-python
python scripts/oak4_fp16.py work/400p/depthpro2-s-640x400-float-htp.dlc --size 640 400
```

For the headless live benchmark, add `--benchmark --report work/live.json`. Add `--device DEVICE` to select an OAK by ID, IP address, or USB path. The 320 × 200 archive uses the same runner with `--size 320 200` and its corresponding DLC. Optional `--manual-exposure SHUTTER_US ISO` fixes exposure and verifies the reported sensor values.

The DLC consumes `pixel_values` as FP32 NHWC RGB in `[0, 1]`, with batch size one. It returns a FP32 `inverse_depth` map at the input resolution. The on-camera preview bridge sends RGB bytes and FP16 inverse depth to the host to reduce transfer size. The display uses a fixed inverse-depth range after the initial finite frame, with invalid pixels shown in black. For metric depth, use the focal length in pixels for the actual cropped and resized camera image and calculate `depth_m = f_px / (width * inverse_depth)` for positive, finite inverse depth.

See [BUILD.md](BUILD.md) for the pinned Apple checkpoint, ONNX export, Qualcomm conversion, and hardware verification commands.

## License and attribution

Apple Machine Learning Research Model is licensed under the Apple Machine Learning Research Model License Agreement.

The DLCs are model derivatives. Their use and redistribution are limited to Research Purposes as defined by the [Apple model license](licenses/LICENSE_MODEL), including non-commercial scientific research and academic development. The [model notice](models/NOTICE.txt) documents the changes. Copies of Apple's [software license](licenses/LICENSE) and [third-party acknowledgements](licenses/ACKNOWLEDGEMENTS) are included.

Please cite Peiyun Hu et al., *Depth Pro 2: Sharp and Temporally Consistent Metric Monocular Depth* (2026). [Paper](https://arxiv.org/abs/2611.26603) · [Apple's source and citation](https://github.com/apple-aiml-research/ml-depth-pro-2/tree/aa389cbb0b74341664ed663a0966c859905cd6c0)
