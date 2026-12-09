# OAK 4 D Pro measurements

The published DLCs were tested on a Luxonis OAK 4 D Pro with the Hexagon V73 HTP and SNPE 2.41.0.251128145156_191518. Each invocation processes one image.

- **320 × 200 SDK throughput.** The five-second `snpe-throughput-net-run` loop reported 255 inferences and 50.84 inferences/s.
- **640 × 400 native inference.** From `snpe-net-run` profiling, 55 timed frames after 5 warm-up frames gave 91.33 ms median, 91.77 ms p95, and 10.95 inferences/s from the mean. [Timing JSON](640x400-native.json)
- **Live RGB to depth.** DepthAI 3.13.0, RGB camera at 15 FPS, 8,333 µs manual exposure and ISO 192, direct 5 Gb/s USB-C data and PoE camera power. Each run timed 40 output intervals. The 320 × 200 build reached 14.99 depth maps/s, with 66.88 ms median and 68.15 ms p95 between outputs. The 640 × 400 build reached 9.98 depth maps/s, with 100.05 ms median and 101.76 ms p95. [320 × 200 timing](320x200-live.json) · [640 × 400 timing](640x400-live.json)

The native timings measure SDK inference. The live timing includes RGB capture, on-device image preparation and inverse-depth inference, and transfer to the host. [Fixture comparisons](fixture-parity.json) report absolute inverse-depth error against PyTorch on the two export fixtures and two further held-out images per size.

A fresh 640 × 400 rebuild produced a different HTP cache from the packaged DLC. It returned finite outputs for both reference fixtures and measured 9.00 live depth maps/s under the same preview settings. The published archive is the DLC used for the 9.98 FPS measurement. [Rebuilt DLC timing](640x400-rebuilt-live.json)
