# Contributing to Sorrel

## Getting help

Use [GitHub Discussions](https://github.com/caniko/sorrel/discussions) for usage and workflow questions, curation advice, and general help.

Use [GitHub Issues](https://github.com/caniko/sorrel/issues) for bug reports, feature requests, data compatibility reports, and hardware verification results. Include the Sorrel version or commit, OS, backend, and the smallest public or synthetic example that reproduces the problem. Do not upload private recordings or credentials. See [SECURITY.md](SECURITY.md) for security vulnerabilities.

## User support

For usage questions, installation help, or troubleshooting, open a [GitHub issue](https://github.com/caniko/sorrel/issues). Describe what you tried and what happened.

## Pull requests

Pull request creation on `caniko/sorrel` is restricted to repository collaborators (`collaborators_only`). Non-collaborators can propose a patch by opening an issue with a link to a fork branch or attaching a unified diff (`git format-patch` or `git diff`), or ask on an issue for collaborator access if you plan to contribute ongoing changes or help test on hardware we do not have.

Collaborators should open pull requests against `trunk`, describe the problem, what changed, and which checks ran, and include a regression test for behavior changes where possible. Keep statements about the published release separate from changes on `trunk`.

## Platform and hardware testing needed

We do not have native access to every OS and GPU combination Sorrel targets. Reports on any item below are especially helpful—post results on the matching tracking issue with OS version, CPU/GPU model, driver or ROCm/CUDA/macOS version, Python/`uv`/Nix environment, and command output (never private data).

### Checklist

- [ ] **macOS Apple Silicon (`aarch64-darwin`, Metal/MPS) — [#98](https://github.com/caniko/sorrel/issues/98)**
  - Build `nix build .#lupin-mps` in Sorrel. In the pinned [`caniko/spikeinterface`](https://github.com/caniko/spikeinterface/blob/de45fd3d74912ecec624cd75a3ac8c220bc996df/nix/smoke.py) checkout, enter `nix develop .#mps` and run `python nix/smoke.py --device mps`.
  - Run `sorrel rerun --list-sorters --json` inside `nix develop .#lupin-mps` and confirm `gpu.backend == "mps"`.
  - Run `sorrel rerun <dataset> --cluster <id> --sorter lupin --device mps` and verify `resolved_device == "mps"` and GUI cancel behavior.
- [ ] **macOS Intel (`x86_64-darwin`, CPU) — [#98](https://github.com/caniko/sorrel/issues/98)**
  - Verify `sorrel rerun <dataset> --cluster <id> --sorter lupin --device cpu` or `--sorter spykingcircus2 --device cpu`.
- [ ] **Windows (`x86_64-pc-windows`, native runtime + CUDA) — [#99](https://github.com/caniko/sorrel/issues/99)**
  - Run `cargo test --locked -p sorrel --no-default-features rerun::tests` natively to exercise Win32 Job Object grandchild termination on cancel and timeout.
  - Verify `sorrel rerun --list-sorters --json` finds `uv.exe`, `py -3`, or `SORREL_PYTHON` (including paths with spaces).
  - Run `sorrel rerun <dataset> --cluster <id> --sorter lupin --device cuda` and `--sorter kilosort4 --device cuda` on an NVIDIA GPU.
- [ ] **Linux NVIDIA CUDA & AMD ROCm (`x86_64-linux`, real GPUs) — [#100](https://github.com/caniko/sorrel/issues/100)**
  - Verify `lupin` on real CUDA (`nix develop .#lupin-cuda`, `--device cuda`) and real ROCm (`nix develop .#lupin-rocm`, `--device rocm`), confirming `resolved_device` matches without CPU fallback.
  - Verify bounded-crop runs for `kilosort4`, `vanillasort` (`>=0.2.2`, `>=4` contacts/shank, `>12 kHz`), `dartsort` (Python `>=3.12`), and `rtsort` on real GPU hardware.
  - Confirm unavailable explicit devices (for example `--device cuda` on a ROCm-only or CPU-only host) fail closed.
- [ ] **Held-out real-recording calibration (Ship Gates A & B) — [#101](https://github.com/caniko/sorrel/issues/101)**
  - Evaluate `sorrel rehome` against "return to parent" and `sorrel suggest` across held-out recordings (whole re-homes, absent-destination splits, amplitude-tail/PC-lasso/drift-epoch splits, mixed fragments, sparse `<30`-spike units).
  - Compare blinded Feature A alone vs Feature A + advisory `sorrel rerun` on ambiguous donors at a fixed false-transfer ceiling.

## Build and check a change

Run these commands from the repository root. The default Nix shell supplies the project toolchain and native dependencies:

```sh
nix develop
cargo build --release -p sorrel
cargo test --workspace
cargo clippy --workspace --all-targets -- --deny warnings
```

The [CI workflow](.github/workflows/ci.yaml) also tests and lints with default features disabled. Run these when changing feature gates or input backends:

```sh
cargo test --workspace --no-default-features
cargo clippy --workspace --all-targets --no-default-features -- --deny warnings
```

Run `nix fmt` from the repository root to apply the flake's formatter. The docs live in `docs/src/`; run `mdbook build docs` in the Nix shell, as the [docs derivation](nix/site.nix) does. Use `mdbook serve docs` to preview them locally.
