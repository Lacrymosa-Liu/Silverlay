# 0.7.1 portrait development build · Windows validation

Source code: `337960df4be0b83fe0b9063d328a3d52f1cf8107` (the README-only changes after this commit do not change application code).

- Physical Windows PC, NVIDIA GeForce RTX 4060 Laptop GPU (OpenCL available, no reported fallback for the measured colour operation).
- Reused the existing portable Windows runtime (CPython 3.12, pinned application dependencies), copied the compatible 0.7.1 baseline resources and verified 278 overlay files against their SHA-256 manifest. This is an in-place portable build validation, not a fresh network installer validation.
- The actual desktop application opened the window-light portrait, detected the face, performed automatic retouch with hair enabled and exported JPEG. Automatic edit took approximately 5.89 seconds in this run. GUI and MCP export matched exactly (maximum pixel difference 0; same parameter patch), and an additional colour/film preset export matched exactly.
- Installed launcher opened a responding Silverlay window. Cloud regression: 649 passed, 1 skipped, 6 subtests passed.
- This is one Windows hardware/configuration and one portrait for end-to-end parity. Additional portrait and hair coverage was assessed separately in the cloud. No claim of universal image quality or a fully verified public release.
