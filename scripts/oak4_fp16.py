"""Run a one-frame FP16 Depth Pro 2-S DLC on an OAK 4 Hexagon HTP."""

import argparse
from collections import deque
from datetime import timedelta
import json
from pathlib import Path
from time import perf_counter

import depthai as dai
import numpy as np


CAMERA_FPS = 15
TIMEOUT = timedelta(seconds=15)
TIMED_INTERVALS = 40

CAMERA_BRIDGE = """import numpy as np

while True:
    frame = node.io['camera'].get()
    rgb = np.array(frame.getData(), dtype=np.uint8).reshape({shape!r})
    exposure = np.asarray(
        [round(frame.getExposureTime().total_seconds() * 1e6), frame.getSensitivity()],
        dtype=np.int32,
    )
    del frame
    inputs = NNData()
    inputs.addTensor('pixel_values', rgb.astype(np.float32) / np.float32(255),
                     dataType=TensorInfo.DataType.FP32)
    node.io['input'].send(inputs)
    result = node.io['inference'].get()
    output = NNData()
    output.addTensor('inverse_depth', np.asarray(result.getTensor('inverse_depth'), dtype=np.float16),
                     dataType=TensorInfo.DataType.FP16)
    output.addTensor('rgb', rgb, dataType=TensorInfo.DataType.U8F)
    output.addTensor('exposure', exposure, dataType=TensorInfo.DataType.INT)
    node.io['output'].send(output)
"""


def get_message(queue):
    message = queue.get(TIMEOUT)
    if message is None:
        raise RuntimeError("Timed out waiting for inverse depth from the OAK")
    return message


def check_fixtures(pipeline, network, fixture_path, shape):
    with np.load(fixture_path) as fixture:
        samples = fixture["pixels"]
        references = fixture["inverse_depth"]
    _, height, width, _ = shape
    if samples.shape[1:] != (3, height, width) or references.shape != (len(samples), height, width):
        raise ValueError("Fixture dimensions must match the DLC resolution")
    if len(samples) == 0:
        raise ValueError("The fixture must contain at least one sample")

    incoming = network.input.createInputQueue()
    outgoing = network.out.createOutputQueue()
    pipeline.start()
    for index, (sample, reference) in enumerate(zip(samples, references)):
        data = dai.NNData()
        nhwc = np.ascontiguousarray(sample.transpose(1, 2, 0)[None], dtype=np.float32)
        data.addTensor("pixel_values", nhwc, dataType=dai.TensorInfo.DataType.FP32)
        incoming.send(data)
        result = get_message(outgoing)
        values = np.asarray(result.getTensor("inverse_depth"), dtype=np.float32).reshape(height, width)
        if not np.isfinite(values).all():
            raise RuntimeError(f"Sample {index} contained non-finite inverse depth")
        error = np.abs(values - reference)
        print(f"Sample {index}: MAE {error.mean():.6g}, "
              f"p95 absolute error {np.quantile(error, .95):.6g}", flush=True)


def camera_frames(pipeline, network, shape, exposure):
    _, height, width, _ = shape
    camera = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A, sensorFps=CAMERA_FPS)
    if exposure is not None:
        camera.initialControl.setManualExposure(*exposure)
    rgb_output = camera.requestOutput((width, height), dai.ImgFrame.Type.RGB888i,
                                      dai.ImgResizeMode.CROP, fps=CAMERA_FPS)
    bridge = pipeline.create(dai.node.Script)
    bridge.setScript(CAMERA_BRIDGE.format(shape=shape))
    bridge.inputs["camera"].setBlocking(False)
    bridge.inputs["camera"].setMaxSize(1)
    rgb_output.link(bridge.inputs["camera"])
    bridge.outputs["input"].link(network.input)
    network.out.link(bridge.inputs["inference"])
    outgoing = bridge.outputs["output"].createOutputQueue(maxSize=2, blocking=True)
    pipeline.start()

    if exposure is not None:
        target_shutter, target_iso = exposure
        for _ in range(12):
            message = get_message(outgoing)
            shutter, iso = np.asarray(message.getTensor("exposure")).reshape(2)
            shutter_ok = abs(shutter - target_shutter) <= max(100, target_shutter * .02)
            iso_ok = abs(iso - target_iso) <= max(4, target_iso * .03)
            if shutter_ok and iso_ok:
                print(f"Manual exposure verified at {shutter} µs and ISO {iso}", flush=True)
                break
        else:
            raise RuntimeError(f"Manual exposure did not settle. Last frame was {shutter} µs and ISO {iso}")

    while True:
        message = get_message(outgoing)
        rgb = np.asarray(message.getTensor("rgb"), dtype=np.uint8).reshape(height, width, 3)
        depth = np.asarray(message.getTensor("inverse_depth"), dtype=np.float32).reshape(height, width)
        yield rgb, depth


def benchmark(frames, args):
    times = []
    invalid_frames = 0
    for index, (_, depth) in enumerate(frames):
        if index < 12:
            continue
        if not np.isfinite(depth).all():
            invalid_frames += 1
            if invalid_frames > TIMED_INTERVALS:
                raise RuntimeError("Too many non-finite frames to complete the live benchmark")
            continue
        times.append(perf_counter())
        if len(times) == TIMED_INTERVALS + 1:
            break
    intervals = np.diff(times)
    width, height = args.size
    report = {
        "width": width,
        "height": height,
        "window": 1,
        "precision": "FP16 HTP",
        "camera_fps": CAMERA_FPS,
        "timed_intervals": len(intervals),
        "invalid_frames_skipped": invalid_frames,
        "live_fps": float(len(intervals) / (times[-1] - times[0])),
        "median_frame_interval_ms": float(np.median(intervals) * 1000),
        "p95_frame_interval_ms": float(np.percentile(intervals, 95) * 1000),
    }
    result = json.dumps(report, indent=2) + "\n"
    if args.report is not None:
        args.report.write_text(result)
    print(result, end="", flush=True)


def show_preview(frames, width, height, ceiling):
    import cv2

    title = f"OAK 4 Depth Pro 2-S | {width} x {height} | FP16"
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    timestamps = deque(maxlen=25)
    floor = None
    try:
        for rgb, depth in frames:
            valid = np.isfinite(depth)
            if floor is None and valid.any():
                floor = min(float(np.percentile(depth[valid], 1)), ceiling - 1e-6)
            display_floor = floor if floor is not None else ceiling - 1e-6
            scaled = (np.where(valid, depth, display_floor) - display_floor) / (ceiling - display_floor)
            colors = cv2.applyColorMap(np.clip(scaled * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
            colors[~valid] = 0
            side_by_side = np.hstack((cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), colors))
            timestamps.append(perf_counter())
            fps = (len(timestamps) - 1) / (timestamps[-1] - timestamps[0]) if len(timestamps) > 1 else 0
            invalid = depth.size - int(valid.sum())
            label = f"RGB | inverse depth | {fps:.1f} FPS"
            if invalid:
                label += f" | {invalid:,} invalid pixels"
            cv2.putText(side_by_side, label, (8, height - 10), cv2.FONT_HERSHEY_SIMPLEX,
                        .48, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow(title, side_by_side)
            if cv2.waitKey(1) & 0xFF in (27, ord("q"), ord("Q")):
                break
            try:
                if cv2.getWindowImageRect(title)[2] < 1:
                    break
            except cv2.error:
                break
    finally:
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dlc", type=Path)
    parser.add_argument("--size", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"), required=True)
    parser.add_argument("--device", help="OAK device ID, IP address, or USB port name")
    parser.add_argument("--manual-exposure", type=int, nargs=2, metavar=("SHUTTER_US", "ISO"))
    parser.add_argument("--display-ceiling", type=float, default=.98584)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--benchmark", action="store_true", help="Measure live throughput without a window")
    modes.add_argument("--fixture", type=Path, help="Replay and compare the export script's reference .npz")
    parser.add_argument("--report", type=Path, help="Save the live benchmark as JSON")
    args = parser.parse_args()
    width, height = args.size
    if (width, height) not in ((320, 200), (640, 400)):
        parser.error("available sizes are 320 200 and 640 400")
    if args.report and not args.benchmark:
        parser.error("--report requires --benchmark")
    if args.manual_exposure and min(args.manual_exposure) <= 0:
        parser.error("--manual-exposure requires a positive shutter duration and ISO")
    if not np.isfinite(args.display_ceiling) or args.display_ceiling <= 0:
        parser.error("--display-ceiling must be finite and positive")

    dlc = args.dlc.resolve(strict=True)
    shape = (1, height, width, 3)
    device = dai.Device(dai.DeviceInfo(args.device)) if args.device else dai.Device()
    with device, dai.Pipeline(device) as pipeline:
        if device.getPlatform() != dai.Platform.RVC4:
            raise RuntimeError("This model requires a Luxonis OAK RVC4 device")
        network = pipeline.create(dai.node.NeuralNetwork)
        network.setModelPath(dlc)
        network.setBackend("snpe")
        network.setBackendProperties({"runtime": "dsp", "performance_profile": "default"})
        network.setNumInferenceThreads(1)
        if args.fixture is not None:
            check_fixtures(pipeline, network, args.fixture, shape)
        else:
            frames = camera_frames(pipeline, network, shape, args.manual_exposure)
            if args.benchmark:
                benchmark(frames, args)
            else:
                show_preview(frames, width, height, args.display_ceiling)


if __name__ == "__main__":
    main()
