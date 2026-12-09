# Rebuild the FP16 DLCs

The export uses Apple's pinned Depth Pro 2-S source and checkpoint, PyTorch on CPU, ONNX opset 17, and Qualcomm SNPE 2.41.0.251128145156_191518 from a pinned Luxonis ModelConverter RVC4 container. The recommended conversion host is x86-64 Linux with Docker. The build also supports a Linux arm64 host with a static x86-64 QEMU executable.

## Export the two static ONNX graphs

Review the [model license](licenses/LICENSE_MODEL) before downloading the upstream checkpoint. The example uses Python 3.12 and the versions used for the export.

```sh
mkdir -p work
git clone https://github.com/apple-aiml-research/ml-depth-pro-2.git work/apple
git -C work/apple checkout --detach aa389cbb0b74341664ed663a0966c859905cd6c0
curl --fail --location \
  https://huggingface.co/apple/DepthPro2-S/resolve/903a1c1ade918831d138adcc4aedbcc8f4da0078/model.safetensors \
  --output work/depthpro2-s.safetensors

python3.12 -m venv .venv-export
. .venv-export/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1 torchvision==0.24.1
python -m pip install ./work/apple numpy==2.5.4 pillow==13.0.0 timm==1.0.31 \
  safetensors==0.8.0 onnx==1.23.2

python scripts/export_depth.py --apple-source work/apple --checkpoint work/depthpro2-s.safetensors \
  --size 320 200 --output work/depthpro2-s-320x200
python scripts/export_depth.py --apple-source work/apple --checkpoint work/depthpro2-s.safetensors \
  --size 640 400 --output work/depthpro2-s-640x400
```

The exporter checks the checkpoint SHA-256, runs Apple's single-frame FP32 reference, fits Apple's FP16 range adjustments, and verifies PyTorch output parity before exporting. It writes an ONNX model with an NCHW RGB input and an NPZ containing the test inputs and FP32 reference inverse depth. The Apple source supplies the causal step and its edge padding and output crop.

## Prepare the Qualcomm HTP cache

```sh
scripts/build_fp16.sh work/depthpro2-s-320x200.onnx
scripts/build_fp16.sh work/depthpro2-s-640x400.onnx
```

On arm64 set `QEMU_X86_64` to the absolute path of an installed `qemu-x86_64-static` binary before running the commands. The script invokes the x86-64 container tools through that binary. Docker retrieves the pinned image if needed.

The script converts ONNX to an intermediate SNPE DLC and creates an offline HTP cache targeting `sm8550`, the SDK profile used for the tested Hexagon V73 OAK 4. It preserves FP32 I/O, names `inverse_depth` as the output, sets optimization level 2 and disables advanced activation fusion. SNPE changes the input layout to NHWC. The graph-preparation log should report FP16 precision and successful cache creation. The `*-float-htp.dlc` files are the device artifacts. The SNPE SDK is supplied by the container. [Luxonis offline SNPE conversion documentation](https://docs.luxonis.com/software-v3/ai-inference/conversion/rvc-conversion/offline/snpe)

The checksums in `models/` identify the released archives and DLCs. Rebuilds should be checked by running the reference fixtures and comparing numerics on the target.

## Replay the FP32 fixtures on hardware

Install DepthAI 3.13.0 in the environment running the OAK script. The runner transposes the reference RGB samples to NHWC and submits them as FP32 to the SNPE DSP backend. It verifies that the returned maps are finite and reports error against the PyTorch reference.

```sh
python scripts/oak4_fp16.py work/depthpro2-s-320x200-float-htp.dlc \
  --size 320 200 --fixture work/depthpro2-s-320x200.npz
python scripts/oak4_fp16.py work/depthpro2-s-640x400-float-htp.dlc \
  --size 640 400 --fixture work/depthpro2-s-640x400.npz
```

The same runner accepts the packaged DLCs after extraction.
