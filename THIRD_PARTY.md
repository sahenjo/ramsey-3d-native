# Third-party components

This repository distributes the native application's source. `Cargo.lock` pins the exact crate versions and registry checksums; it does not contain those crates. The project's MIT license does not replace their licenses.

## Direct dependencies

| Crate (locked version) | License declared upstream |
| --- | --- |
| bytemuck 1.25.2 | Zlib OR Apache-2.0 OR MIT |
| egui, egui-wgpu, egui-winit 0.38.1 | MIT OR Apache-2.0 |
| glam 0.30.10 | MIT OR Apache-2.0 |
| png 0.17.16 | MIT OR Apache-2.0 |
| pollster 0.4.0 | Apache-2.0 or MIT (upstream uses the older slash notation) |
| rand_chacha 0.3.1, rand_core 0.6.4 | MIT OR Apache-2.0 |
| wgpu 30.0.2 | MIT OR Apache-2.0 |
| winit 0.30.13 | Apache-2.0 |

## Fonts

On Windows the application tries fonts that are already installed on the user's system. Do not copy those font files into this repository or an installer. The separate egui fallback fonts can be embedded in the resulting executable. The locked [epaint_default_fonts 0.38.1 font directory](https://docs.rs/crate/epaint_default_fonts/0.38.1/source/fonts/) includes font-specific notices: `OFL.txt`, `UFL.txt` and `emoji-icon-font-mit-license.txt`. Its package license includes OFL-1.1 and Ubuntu-font-1.0 in addition to the code license.

## Release boundary

- **Source release:** verify that all contributed code, shader sources and documentation may be offered under MIT. Check any branches, tags, issues, pull requests, workflow logs or release assets added since the last review before changing repository visibility. Do not add local captures, personal files or build artifacts.
- **Binary release:** inventory what was actually linked or embedded for that target, including transitive crates, fonts and other assets. Distribute their applicable licenses, copyright and attribution notices (including upstream NOTICE files where required). The direct-dependency table is not a binary notice bundle.
