{
  pkgs,
  craneLib,
  commonArgs,
  cargoArtifacts,
  runtimeLibs,
  sorrel,
  testSrc,
  hmModule,
}: let
  inherit (pkgs) lib;

  # Evaluate the Home Manager module against a stub `home.packages`.
  hmPackages = enable:
    (lib.evalModules {
      modules = [
        hmModule
        {options.home.packages = lib.mkOption {type = lib.types.listOf lib.types.package;};}
        {programs.sorrel.enable = enable;}
      ];
      specialArgs = {inherit pkgs;};
    })
    .config
    .home
    .packages;
  # In Nix's Linux build sandbox, `/` is projected to unmapped overflowuid
  # (65534), so rerun's fail-closed job-root ownership check (`uid == 0 ||
  # uid == euid`) rightly rejects every path under `/`. Exclude only the 17
  # job-root-requiring rerun tests (keeping direct `run_sidecar` cancel,
  # timeout, and log-tail tests enabled via `pkgs.python3`); those 17 tests
  # run natively in ci.yaml (`cargo test --workspace`), native-test-macos,
  # and native-test-windows.
  sandboxRerunFilter = "not ((package(sorrel) & binary(rerun_probe)) | (package(sorrel) & binary(sorrel) & ((test(/^rerun::tests::subprocess::/) & not (test(=rerun::tests::subprocess::cancel_kills_the_process_group_and_reaps_the_leader) | test(=rerun::tests::subprocess::timeout_kills_the_process_group_and_reaps_the_leader) | test(=rerun::tests::subprocess::overflowing_stdout_and_stderr_keep_only_their_tails))) | test(/^rerun::tests::job_/) | test(=rerun::tests::uv_fallback_supplies_only_paired_options_before_the_script))))";
in
  {
    default = sorrel;

    clippy = craneLib.cargoClippy (commonArgs
      // {
        inherit cargoArtifacts;
        # `dev` is additive (nothing is cfg(not(feature = "dev"))), so one
        # pass with it lints the default build too.
        cargoClippyExtraArgs = "--workspace --all-targets --features sorrel/dev -- --deny warnings";
      });

    hm-module =
      assert hmPackages true == [sorrel];
      assert hmPackages false == [];
        pkgs.runCommand "sorrel-hm-module" {} "touch $out";
  }
  // lib.optionalAttrs pkgs.stdenv.hostPlatform.isLinux {
    # Every workspace test, the UI snapshot states included: they rasterise
    # on the pinned Mesa lavapipe (as in the dev shell) and must not skip.
    # hdf5 is a default feature, so this also runs the NWB and rez.mat
    # readers against release/fixtures (a separate HDF5 check would rebuild
    # every test binary and run the runner out of memory in flake check).
    workspace-tests = craneLib.cargoNextest (commonArgs
      // {
        inherit cargoArtifacts;
        src = testSrc;
        nativeCheckInputs = (commonArgs.nativeCheckInputs or []) ++ [pkgs.python3];
        # ponytail: the sandbox has no /etc/resolv.conf and libp2p's
        # with_websocket always builds its DNS transport from it, so the
        # remote round trips run only in ci.yaml's cargo lane. Hand-building
        # the websocket transport (swarm.rs, relay.rs) would bring them here.
        cargoNextestExtraArgs = "--workspace --no-fail-fast -E 'not (package(sorrel-remote) & binary(round_trip)) & (${sandboxRerunFilter})'";
        SORREL_LAVAPIPE_ICD = "${pkgs.mesa}/share/vulkan/icd.d/lvp_icd.${pkgs.stdenv.hostPlatform.uname.processor}.json";
        SORREL_REQUIRE_GPU = "1";
        LD_LIBRARY_PATH = lib.makeLibraryPath runtimeLibs;
        preCheck = ''
          export HOME=$(mktemp -d)
          export XDG_RUNTIME_DIR=$HOME
        '';
        # A separate Cargo invocation keeps workspace features (including
        # Rayon and the native IO backends) out of these portable library tests.
        postCheck = ''
          cargoWithProfile test --locked --no-default-features --lib \
            -p sorrel-compute -p sorrel-io -p sorrel-data
        '';
      });

    # `sorrel dev ...` (bench, learn) and the bench results DB live behind the
    # optional `dev` feature, which workspace-tests does not enable.
    dev-tests = craneLib.cargoNextest (commonArgs
      // {
        inherit cargoArtifacts;
        src = testSrc;
        nativeCheckInputs = (commonArgs.nativeCheckInputs or []) ++ [pkgs.python3];
        cargoNextestExtraArgs = "-p sorrel -p sorrel-data --features sorrel/dev --no-fail-fast -E '${sandboxRerunFilter}'";
        preCheck = ''
          export HOME=$(mktemp -d)
          export XDG_RUNTIME_DIR=$HOME
        '';
      });
  }
