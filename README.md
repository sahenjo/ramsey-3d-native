# Ramsey 3D Native

An interactive desktop experiment for visualising a single-qubit Ramsey sequence, phase evolution and simulated readout. Built with Rust, wgpu and egui. It is an exploratory simulation, not a calibrated device model, a hardware control interface or an AI evaluation.

## Run

A recent Rust toolchain supporting edition 2024 and a compatible graphics driver are required. The original implementation was developed and verified on Windows with an NVIDIA RTX 5070 Ti and Vulkan hardware ray tracing. The renderer also has a raster path; other hardware and operating systems have not been independently verified. On Windows the interface uses available system fonts; egui provides fallback fonts.

```sh
cargo run --release --locked
```

Controls include the Bloch globe, phase over time, cosine/sine/direct readout, coherence decay, shot simulation, echo and 3D/2D views.

## Checks and captures

```sh
cargo test --locked
cargo run --release --locked -- --self-test
cargo run --release --locked -- --capture-tour tour_captures
```

The unit tests are CPU-side. The self-test and capture tour invoke the actual GPU renderer; run them only on a compatible machine with sufficient resources. The capture tour writes screenshots to the specified output directory. Generated screenshots, videos and build artifacts are not tracked.

The separate browser demo is part of the portfolio project. This repository contains the original native application only. Simulation results do not represent measured quantum hardware data; explanations and model assumptions may contain errors.

## License

The project's original Rust code, WGSL shaders and documentation are available under the [MIT License](LICENSE). Dependencies and fonts retain their own licenses. See [Third-party components](THIRD_PARTY.md) before distributing a compiled application.
