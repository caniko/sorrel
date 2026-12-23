{
  description = "Sorrel — spike-sorting curation GUI";

  inputs = {
    harbor-rs.url = "github:caniko/harbor-rs/d43ae828e6c33744f744b1d84df8e632c6cee4a9";
    harbor-rs-cross-macos = {
      url = "github:caniko/harbor-rs/d43ae828e6c33744f744b1d84df8e632c6cee4a9?dir=cross-macos";
      inputs.nixpkgs.follows = "nixpkgs";
      inputs.harbor-rs.follows = "harbor-rs";
    };

    # Pinned SDK used by harbor-rs's reproducible osxcross builder.
    harbor-macos-sdk-pin.url = "github:caniko/harbor-macos-sdk-pin/01e236479cc01242a8d86dc66322b89302962af9";

    nix-appimage = {
      url = "github:ralismark/nix-appimage";
      inputs.nixpkgs.follows = "nixpkgs";
    };

    nixpkgs.follows = "harbor-rs/nixpkgs";
    rust-overlay.follows = "harbor-rs/rust-overlay";
    flake-parts.follows = "harbor-rs/flake-parts";

    spikeinterface = {
      url = "github:caniko/spikeinterface/feat/nix-flake-harbor-py-lupin";
      inputs.nixpkgs.follows = "nixpkgs";
    };

    # Static project-site generator for the landing page (built via crane below).
    plinth = {
      url = "github:caniko/plinth/633bf7780bd09c1feb3cc675ec0ddc6c225827a9";
      flake = false;
    };
  };

  outputs = inputs @ {
    self,
    nixpkgs,
    harbor-rs,
    harbor-rs-cross-macos,
    harbor-macos-sdk-pin,
    nix-appimage,
    flake-parts,
    rust-overlay,
    plinth,
    spikeinterface,
    ...
  }: let
    supportedSystems = ["x86_64-linux" "aarch64-linux" "aarch64-darwin"];
    flakeOutputs = {
      homeManagerModules.default = import ./nix/hm-module.nix self;

      # This is the sole simit project configuration source.  Keep CI and
      # release policy next to the flake outputs it describes; simit.toml is
      # intentionally not used.
      simitConfig = let
        qualification = map (check: ".#checks.x86_64-linux.${check}") [
          "clippy"
          "default"
          "formatting"
          "hm-module"
          "workspace-tests"
          "dev-tests"
          "nwb-export-assets"
          "binstall-metadata"
          "binstall-metadata-sorrel-remote"
        ];
      in {
        flake.mode = "custom";
        ci = {
          platform = "github";
          provider = "actions";
          runtime = "nix";
          runner = "ubuntu-24.04";
          # Evaluate here; the coverage-checked Nix group realizes every check
          # once without running multiple Crane builds on the same runner.
          components = ["flake-evaluation"];
          workspace = true;
          workspace_strategy = "aggregate";
          # PRs qualify branches; push CI runs on trunk only. A branch push run
          # shares the PR run's concurrency group, gets cancelled, and shows up
          # as a failed check that blocks the merge.
          push_branches = ["trunk"];
          # Publish the workspace crates in dependency order through simit's
          # trusted publisher (simit-crates-io environment, restricted to trunk).
          publish_crates = true;
          publish_strategy = "coordinated";
          with_audit = true;
          with_deny = true;
          # Run the cross-built sorrel.exe and Windows wheel on real Windows:
          # wine's shader compiler is not Microsoft's, so DX12 only proves out here.
          target_smokes = [
            {
              id = "windows";
              nix_build = ".#packages.x86_64-linux.sorrel-windows-smoke";
              runner = "windows-2025";
              shell = "pwsh";
              run = "./release/smoke-windows.ps1";
              # Includes the full `sorrel auto` run: uv installs SpikeInterface cold.
              timeout_minutes = 60;
              env.RUST_LOG = "info";
              artifacts = {
                name = "windows-smoke";
                paths = ["smoke-out/**"];
              };
            }
            # The release wheel with the nwb/neuroconv extras: sorrel-py's
            # pytest suite (NWB export, NeuroConv interface, the SpikeInterface
            # apply_curation round trip). uv installs the Python stack cold.
            {
              id = "python";
              nix_build = ".#packages.x86_64-linux.sorrel-linux-py-smoke";
              runner = "ubuntu-24.04";
              shell = "bash";
              run = "./release/smoke-python.sh";
              timeout_minutes = 30;
            }
            # No arm64 wheel is built, so the wheel step is skipped there.
            {
              id = "windows-arm64";
              nix_build = ".#packages.x86_64-linux.sorrel-windows-aarch64-smoke";
              runner = "windows-11-arm";
              shell = "pwsh";
              run = "./release/smoke-windows.ps1 -SkipWheel";
              timeout_minutes = 60;
              env.RUST_LOG = "info";
              artifacts = {
                name = "windows-arm64-smoke";
                paths = ["smoke-out/**"];
              };
            }
          ];
          # sorrel's #[cfg(windows)] / #[cfg(target_os = "macos")] paths and
          # the save tests need real OS runs; the Nix tests above only cover Linux.
          native_tests = [
            {
              id = "windows";
              runner = "windows-2025";
              # One failing binary must not hide the rest.
              args = "--workspace --locked --no-fail-fast";
              # The UI snapshot tests render on lavapipe: fetch the Windows
              # build of the dev shell's pinned Mesa (and the Vulkan loader the
              # runner lacks) and fail instead of skipping without it.
              setup = ''
                lava="$RUNNER_TEMP\\lavapipe"
                pwsh -NoProfile -File release/fetch-lavapipe-windows.ps1 -Dir "$lava" -Register
                echo "SORREL_LAVAPIPE_ICD=$lava\\lvp_icd.x86_64.json" >> "$GITHUB_ENV"
                echo "$lava" >> "$GITHUB_PATH"
              '';
              env.SORREL_REQUIRE_GPU = "1";
              timeout_minutes = 90;
            }
            {
              id = "macos";
              runner = "macos-15";
              # Exercise macOS-only extended ACL checks, XDG fallback, and
              # POSIX sidecar subprocess handling without needing Nix/SDK closures.
              args = "-p sorrel --bin sorrel --no-default-features --locked 'rerun::tests::'";
              timeout_minutes = 30;
            }
          ];
          # Public caches only; the private macOS SDK cache is a release concern.
          cache = {
            substituters = [
              "https://attic.candee.baby/canix"
              "https://cache.nixos.org"
            ];
            trusted_public_keys = [
              "canix:lPzPzKrmYqW5Rxa5r0uQWvCqD3S5nx0h2eCy7XD5JM8="
              "cache.nixos.org-1:6NCHdD59X431o0gWypbMrAURkbJ16ZPMQFGspcDShjY="
            ];
          };
          pages = {
            repo = "caniko/sorrel";
            site_output = ".#site";
            source_branch = "trunk";
          };
          # Exact-installable qualification of every x86_64-linux flake check,
          # the lavapipe UI snapshot states included (checks.workspace-tests).
          nix_builds = qualification;
          nix_build = {
            check_systems = ["x86_64-linux"];
            groups.checks = qualification;
            capture_results = true;
            max_jobs = 1;
            cores = 2;
            push_branches = ["trunk"];
            timeout_minutes = 120;
            # The simit that generated the workflows; vars.SIMIT_CI_ENGINE_REVISION overrides.
            engine_revision = "bb75df673d9397e31e1fe8eb9108934364458ae1";
          };
        };
        # Linux closures only: the darwin build depends on the private macOS
        # SDK and must never be published to the public canix cache.
        prebuild = {
          publish_attic = true;
          push_branches = ["trunk"];
          attic_app = ".#push-flake-inputs";
          system_runners.x86_64-linux = "ubuntu-24.04";
          nix_builds = [
            ".#packages.x86_64-linux.sorrel"
            ".#packages.x86_64-linux.sorrel-appimage"
          ];
        };
        release = {
          publish.enforcement = "activated-remote";
          smoke.command = "nix run .#release-smoke --";
          github = {
            repo = "caniko/sorrel";
            target_branch = "trunk";
          };
          # Upload the bundle's wheels (`sorrel-ephys`) after the GitHub
          # release; the PyPI trusted publisher is registered for release.yml.
          pypi.trusted_publishing = true;
          attic = {
            cache = "canix";
            url = "https://attic.candee.baby";
            token_name = "sorrel";
            token_secret = "ATTIC_TOKEN";
          };
          artifacts = {
            runner = "ubuntu-24.04";
            version_attr = "sorrel";
            prebuild_binaries = true;
            # Pull-only credential for the private macOS SDK cache (darwin archive).
            netrc_secret = "HARBOR_MACOS_SDK_NETRC";
            substituters = [
              "https://attic.candee.baby/canix"
              "https://attic.candee.baby/harbor-macos-sdk"
              "https://cache.nixos.org"
            ];
            trusted_public_keys = [
              "canix:lPzPzKrmYqW5Rxa5r0uQWvCqD3S5nx0h2eCy7XD5JM8="
              "harbor-macos-sdk:MLRX9qZASKwDh48UWON67cvYxfEbqvjfIZQmGwt1v1E="
              "cache.nixos.org-1:6NCHdD59X431o0gWypbMrAURkbJ16ZPMQFGspcDShjY="
            ];
            checksum_globs = ["*.tar.gz" "*.zip" "*.AppImage" "*.whl"];
            # Standalone sorrel.exe and sorrelw.exe (the console-free launcher)
            # on the release page, checksummed and signed like the rest;
            # winget and Chocolatey keep using the zip.
            extract = [
              {
                archive = "sorrel-{version}-x86_64-windows.zip";
                member = "sorrel.exe";
                asset = "sorrel-{version}-x86_64-windows.exe";
              }
              {
                archive = "sorrel-{version}-x86_64-windows.zip";
                member = "sorrelw.exe";
                asset = "sorrel-{version}-x86_64-windows-gui.exe";
              }
              {
                archive = "sorrel-{version}-aarch64-windows.zip";
                member = "sorrel.exe";
                asset = "sorrel-{version}-aarch64-windows.exe";
              }
              {
                archive = "sorrel-{version}-aarch64-windows.zip";
                member = "sorrelw.exe";
                asset = "sorrel-{version}-aarch64-windows-gui.exe";
              }
            ];
            build_commands = [
              "git archive --format=tar --prefix=\"sorrel-$VERSION/\" HEAD | gzip -n > \"release/sorrel-$VERSION.tar.gz\""
            ];
          };
        };
        winget = {
          package_id = "Caniko.Sorrel";
          download_repo = "caniko/sorrel";
          zip_archive = "sorrel-{version}-x86_64-windows.zip";
          arm64_zip_archive = "sorrel-{version}-aarch64-windows.zip";
          publisher = "Caniko";
          license = "MIT OR Apache-2.0";
          license_url = "https://github.com/caniko/sorrel/blob/trunk/LICENSE-MIT";
          short_description = "Native GUI for curating spike-sorted electrophysiology data";
          # `sorrel auto` runs its SpikeInterface sidecar through uv.
          dependencies = ["astral-sh.uv"];
          # sorrelw.exe is the console-free launcher; without an alias winget
          # links it under its own name.
          files = [
            {
              path = "sorrel.exe";
              alias = "sorrel";
            }
            {path = "sorrelw.exe";}
          ];
        };
        chocolatey = {
          name = "sorrel";
          download_repo = "caniko/sorrel";
          description = "Native high-performance GUI for manual curation of spike-sorted electrophysiology data.";
          project_url = "https://github.com/caniko/sorrel";
          authors = "Can H. Tartanoglu";
          license_url = "https://github.com/caniko/sorrel/blob/trunk/LICENSE-MIT";
          archive_pattern = "sorrel-{version}-{arch}-windows.zip";
          # chocolatey isn't in nixpkgs yet, and the dev shell no longer ships simit.
          nix_tool = "github:caniko/nixpkgs/add-chocolatey-scoop#chocolatey git+https://github.com/caniko/simit.git?rev=bb75df673d9397e31e1fe8eb9108934364458ae1";
          api_key_secret = "CHOCOLATEY_API_KEY";
          dependencies = [{id = "uv";}];
          # Start-menu entry for the launcher (its exe embeds the icon) and a
          # GUI shim so `sorrelw` returns at once from a terminal.
          shortcuts = [
            {
              name = "Sorrel";
              target = "sorrelw.exe";
              icon = "sorrelw.exe,0";
            }
          ];
          gui_exes = ["sorrelw.exe"];
        };
      };
    };

    mkCommon = system: let
      pkgs = import nixpkgs {
        inherit system;
        overlays = [(import rust-overlay)];
      };

      toolchain = harbor-rs.lib.mkToolchain {
        inherit pkgs;
        toolchainProfile = "nightly";
      };
      inherit (toolchain) craneLib rustToolchain;
      cross = harbor-rs-cross-macos.lib.mkCross {
        inherit pkgs system;
        macosSdkStorePath = harbor-macos-sdk-pin.storePath;
        macosSdkOutputHash = harbor-macos-sdk-pin.outputHash;
        osxSdkVersion = harbor-macos-sdk-pin.sdkVersion;
      };
      cargoConfig = harbor-rs.lib.mkCargoConfig {inherit pkgs;};

      srcFilter = path: type:
        (craneLib.filterCargoSources path type)
        || pkgs.lib.hasSuffix ".wgsl" path
        || pkgs.lib.hasSuffix "crates/sorrel-io/src/nwb/imp/http_vfd.c" path
        # askama templates compiled into sorrel-data (`sorrel report`).
        || pkgs.lib.hasInfix "crates/sorrel-data/templates" path
        # Window icon (include_bytes!) and the Windows resources build.rs embeds.
        || pkgs.lib.hasInfix "crates/sorrel/assets" path
        # BIP-39 list embedded by sorrel-remote's pairing codes.
        || pkgs.lib.hasSuffix "sorrel-remote/wordlist.txt" path
        # SpikeInterface sidecars embedded with include_str!.
        || pkgs.lib.hasSuffix "crates/sorrel/src/sorrel_auto.py" path
        || pkgs.lib.hasSuffix "crates/sorrel-data/src/sorrel_rerun.py" path
        # `sorrel agent-guide`'s primer, also embedded with include_str!.
        || pkgs.lib.hasSuffix "crates/sorrel/src/agent_guide.md" path
        # NWB export's embedded metric definitions and cached schemas.
        || pkgs.lib.hasSuffix "crates/sorrel-data/src/nwb_metrics.tsv" path
        || pkgs.lib.hasSuffix "crates/sorrel-wasm-demo/web/index.js" path
        || pkgs.lib.hasInfix "/crates/sorrel-io/src/nwb_schema/" path
        # Integration test fixtures embedded with include_str!.
        || pkgs.lib.hasInfix "/crates/sorrel-compute/tests/fixtures/si_golden/" path
        || pkgs.lib.hasSuffix "crates/sorrel-io/tests/fixtures/000719.zmetadata" path;
      src = pkgs.lib.cleanSourceWith {
        src = ./.;
        filter = srcFilter;
      };
      # The tests also read the UI snapshot PNGs and the committed phy fixture.
      testSrc = pkgs.lib.cleanSourceWith {
        src = ./.;
        filter = path: type:
          srcFilter path type
          || pkgs.lib.hasInfix "/tests/snapshots/" path
          || pkgs.lib.hasInfix "/release/fixtures/" path;
      };
      deps = import ./nix/deps.nix {inherit pkgs;};

      rustPackages = import ./nix/rust-packages.nix {
        inherit pkgs craneLib src deps;
      };
      inherit (rustPackages) sorrel sorrelRelay commonArgs cargoArtifacts;

      sorrelVersion = (builtins.fromTOML (builtins.readFile ./Cargo.toml)).workspace.package.version;
      darwinLinkerArgs = let
        osxcross = cross.osxcrossToolchain;
        ld = "${osxcross}/bin/arm64-apple-${osxcross.darwinTarget}-ld";
      in
        pkgs.lib.optionalAttrs (osxcross != null) {
          # osxcross provides a prefixed Mach-O linker, but Clang can otherwise
          # pick the build host's GNU ld, including in CMake compiler probes.
          CFLAGS_aarch64_apple_darwin = "--ld-path=${ld}";
          CXXFLAGS_aarch64_apple_darwin = "--ld-path=${ld}";
          CARGO_TARGET_AARCH64_APPLE_DARWIN_RUSTFLAGS = "-C link-arg=--ld-path=${ld}";
        };
      crossSorrelPackages = harbor-rs.lib.mkCrossPackages {
        inherit pkgs craneLib cross;
        pname = "sorrel";
        targets = ["aarch64-linux" "windows" "windows-aarch64" "darwin-aarch64"];
        commonArgs = {
          inherit src;
          version = sorrelVersion;
          strictDeps = true;
          dontUseCmakeConfigure = true;
          inherit (deps) nativeBuildInputs;
          # sorrel-relay rides along in every archive (cargo binstall
          # sorrel-remote); crane installs every executable in the build log.
          cargoExtraArgs = "-p sorrel -p sorrel-remote --locked";
        };
        targetArgs = {
          aarch64-linux = {
            buildInputs = deps.aarch64LinuxBuildInputs;
            inherit (deps) nativeBuildInputs;
            doCheck = false;
          };
          windows = {
            buildInputs = [];
            nativeBuildInputs = deps.nativeBuildInputs ++ [cross.mingwCC cross.mingwBinutils];
            # aws-lc-sys (via libp2p-quic) compiles jitterentropy, which needs
            # winpthreads' <sched.h>; harbor-rs only puts winpthreads on the
            # link path.
            CFLAGS_x86_64_pc_windows_gnu = "-I${cross.winpthreads}/include";
            # This replaces harbor-rs's value, so keep its -L. The GNU ld
            # --no-gc-sections fix for linkme lives in crates/sorrel/build.rs.
            CARGO_TARGET_X86_64_PC_WINDOWS_GNU_RUSTFLAGS = "-L ${cross.winpthreads}/lib";
            doCheck = false;
          };
          # aarch64-pc-windows-gnullvm: harbor-rs supplies llvm-mingw (cc, ar,
          # windres) through depsBuildBuild and the CC_/RC_/linker env.
          windows-aarch64 = {
            buildInputs = [];
            nativeBuildInputs = deps.nativeBuildInputs ++ [pkgs.llvmPackages.lld];
            # aws-lc-sys (via libp2p-quic) compiles jitterentropy, which needs
            # winpthreads' <sched.h>; llvm-mingw's sysroot does not carry it, and nixpkgs'
            # aarch64 winpthreads does not build with clang (winver.h). The
            # headers are arch-neutral, so borrow the x64 package's.
            # CMake links compiler probes; GNU ld on the build host cannot link PE/ARM64.
            # cc-rs/cmake-rs pass --target=aarch64-pc-windows-gnu, but clang 21's
            # resource-root only ships per-target runtime libs under aarch64-w64-windows-gnu.
            CFLAGS_aarch64_pc_windows_gnullvm = "-I${cross.winpthreads}/include -fuse-ld=lld --target=aarch64-w64-windows-gnu";
            CXXFLAGS_aarch64_pc_windows_gnullvm = "-I${cross.winpthreads}/include -fuse-ld=lld --target=aarch64-w64-windows-gnu";
            doCheck = false;
          };
          darwin-aarch64 =
            {
              buildInputs = [];
              inherit (deps) nativeBuildInputs;
              doCheck = false;
            }
            // darwinLinkerArgs;
        };
      };

      # The `_native` extension for the Python wheels (nix/wheel.nix). sorrel-py
      # is its own Cargo workspace, hence the manifest path and lockfile.
      crossSorrelPyPackages = harbor-rs.lib.mkCrossPackages {
        inherit pkgs craneLib cross;
        pname = "sorrel-py";
        targets = ["native" "aarch64-linux" "windows" "darwin-aarch64"];
        commonArgs = {
          inherit src;
          version = sorrelVersion;
          strictDeps = true;
          cargoLock = ./crates/sorrel-py/Cargo.lock;
          cargoExtraArgs = "--manifest-path crates/sorrel-py/Cargo.toml --locked";
          CARGO_TARGET_DIR = "target";
          # crane installs `cargoLock` at the source root.
          preBuild = "cp Cargo.lock crates/sorrel-py/Cargo.lock";
          doCheck = false;
          # crane's default install runs `cargo metadata` at the root, which
          # is the other workspace. Copy the cdylib for whichever target.
          doNotPostBuildInstallCargoBinaries = true;
          installPhaseCommand = ''
            mkdir -p $out/lib
            find target -maxdepth 3 -path '*/release/*' \
              \( -name libsorrel.so -o -name sorrel.dll -o -name libsorrel.dylib \) \
              -exec cp {} $out/lib/ \;
            test -n "$(ls $out/lib)"
          '';
        };
        targetArgs = {
          darwin-aarch64 = darwinLinkerArgs;
          # pyo3 reads the interpreter config on native builds; cross builds
          # use the abi3 defaults.
          native = {
            nativeBuildInputs = [pkgs.python3];
            PYO3_PYTHON = "${pkgs.python3}/bin/python3";
          };
          windows = {
            nativeBuildInputs = [cross.mingwCC cross.mingwBinutils];
            # pyo3's import-lib generator runs dlltool from the vendored
            # (read-only) crate dir, where dlltool writes its temp files.
            PYO3_MINGW_DLLTOOL = pkgs.writeShellScript "dlltool-in-tmp" ''
              cd "''${TMPDIR:-/tmp}" && exec x86_64-w64-mingw32-dlltool "$@"
            '';
          };
        };
      };

      # glibc-2.31 binaries for the Linux tarballs and the AppImage.
      portable = import ./nix/portable.nix {
        inherit pkgs craneLib src;
        version = sorrelVersion;
        appimageRuntime = nix-appimage.appimage-runtimes.${system}.appimage-type2-runtime;
      };
      sorrelAppImage = portable.sorrel-appimage;

      releaseSmoke = pkgs.writeShellApplication {
        name = "sorrel-release-smoke";
        runtimeInputs = with pkgs;
          [coreutils diffutils file findutils gnugrep gzip gnutar unzip]
          ++ lib.optional (system == "x86_64-linux") qemu-user;
        runtimeEnv =
          {SORREL_NWB_FIXTURES = "${./release/fixtures/nwb}";}
          // pkgs.lib.optionalAttrs (system == "x86_64-linux") (let
            arm = pkgs.pkgsCross.aarch64-multiplatform;
          in {
            SORREL_ARM_LD = "${arm.glibc}/lib/ld-linux-aarch64.so.1";
            SORREL_ARM_LIBS = pkgs.lib.makeLibraryPath [arm.glibc arm.stdenv.cc.cc.lib];
          });
        text = ''
          exec bash ${./release/smoke.sh} "$@"
        '';
      };

      plinthProjectArgs = {
        pname = "sorrel-plinth-project";
        src = pkgs.lib.cleanSourceWith {
          src = pkgs.lib.cleanSource plinth;
          # A local override can contain a Cargo target symlink that Crane cannot reuse.
          filter = path: _: path != "${plinth}/target";
        };
        strictDeps = true;
        cargoExtraArgs = "--locked --package plinth-project --bin plinth-project";
        doCheck = false;
      };
      plinthProject = craneLib.buildPackage (plinthProjectArgs
        // {
          cargoArtifacts = craneLib.buildDepsOnly plinthProjectArgs;
        });

      landingWidget = import ./nix/landing-widget.nix {inherit pkgs harbor-rs src;};
      plinthSites = import "${plinth}/nix/project-site.nix" {
        inherit pkgs plinthProject;
        inherit (pkgs) lib;
      };
      siteOutputs = import ./nix/site.nix {
        inherit pkgs landingWidget;
        inherit (plinthSites) mkProjectSite;
        root = ./.;
      };
      inherit (siteOutputs) website docs site;
      sorters = import ./nix/sorters.nix {inherit pkgs system spikeinterface;};
    in {
      inherit
        pkgs
        craneLib
        rustToolchain
        cross
        cargoConfig
        src
        testSrc
        deps
        sorrel
        sorrelRelay
        commonArgs
        cargoArtifacts
        sorrelVersion
        crossSorrelPackages
        crossSorrelPyPackages
        plinthProject
        landingWidget
        website
        docs
        site
        sorters
        releaseSmoke
        portable
        sorrelAppImage
        ;
    };
  in
    flake-parts.lib.mkFlake {inherit inputs;} {
      imports = [flake-parts.flakeModules.partitions];
      systems = supportedSystems;
      flake = flakeOutputs;

      perSystem = {system, ...}: let
        c = mkCommon system;
        inherit
          (c)
          pkgs
          sorrel
          website
          docs
          site
          landingWidget
          sorrelRelay
          cargoConfig
          releaseSmoke
          crossSorrelPackages
          crossSorrelPyPackages
          sorters
          portable
          sorrelVersion
          sorrelAppImage
          ;
      in {
        packages =
          {
            default = sorrel;
            inherit sorrel website docs site;
            landing-widget = landingWidget;
            sorrel-relay = sorrelRelay;
            cargo-config = cargoConfig.configPath;
            release-smoke = releaseSmoke;
          }
          // crossSorrelPackages
          // crossSorrelPyPackages
          // sorters.packages
          // pkgs.lib.optionalAttrs pkgs.stdenv.hostPlatform.isLinux portable
          # Compatibility alias for configs that selected the former HDF5 build.
          // pkgs.lib.optionalAttrs pkgs.stdenv.hostPlatform.isLinux {sorrelHdf5 = sorrel;}
          // pkgs.lib.optionalAttrs (system == "x86_64-linux") {
            release-bundle = import ./nix/release.nix {
              inherit pkgs harbor-rs;
              version = sorrelVersion;
              packages = self.packages.${system};
            };
            # What release/smoke-windows.ps1 runs on a windows runner: the release
            # binary and the Windows wheel, from the release derivations.
            sorrel-windows-smoke = let
              wheel = self.packages.${system}.release-bundle.wheels.windows;
            in
              pkgs.runCommand "sorrel-windows-smoke-${sorrelVersion}" {} ''
                mkdir -p $out
                cp ${self.packages.${system}.sorrel-windows}/bin/sorrel.exe $out/
                cp ${self.packages.${system}.sorrel-windows}/bin/sorrelw.exe $out/
                cp ${wheel}/${wheel.file} $out/
              '';
            # What release/smoke-python.sh installs on a Linux runner.
            sorrel-linux-py-smoke = let
              wheel = self.packages.${system}.release-bundle.wheels.x86_64-linux;
            in
              pkgs.runCommand "sorrel-linux-py-smoke-${sorrelVersion}" {} ''
                mkdir -p $out
                cp ${wheel}/${wheel.file} $out/
              '';
            sorrel-windows-aarch64-smoke = pkgs.runCommand "sorrel-windows-aarch64-smoke-${sorrelVersion}" {} ''
              mkdir -p $out
              cp ${self.packages.${system}.sorrel-windows-aarch64}/bin/sorrel.exe $out/
              cp ${self.packages.${system}.sorrel-windows-aarch64}/bin/sorrelw.exe $out/
            '';
          };

        apps =
          {
            default = {
              type = "app";
              program = "${sorrel}/bin/sorrel";
            };
            release-smoke = {
              type = "app";
              program = "${releaseSmoke}/bin/sorrel-release-smoke";
            };
          }
          // pkgs.lib.optionalAttrs pkgs.stdenv.hostPlatform.isLinux {
            # Simit prebuild publication on trunk (secret ATTIC_TOKEN). Linux
            # outputs only: darwin builds use the private macOS SDK, which must
            # never reach the public canix cache.
            push-flake-inputs = harbor-rs.lib.mkAtticPush {
              inherit pkgs;
              flake = ".";
              paths = [sorrel sorrelAppImage];
              adapter = harbor-rs.lib.mkAdapter {
                attic = {
                  endpoint = "https://attic.candee.baby";
                  cache = "canix";
                  tokenEnvVar = "ATTIC_TOKEN";
                };
              };
            };
          };
      };

      partitions.dev = {
        extraInputsFlake = ./dev;
        module = {inputs, ...}: {
          perSystem = {system, ...}: let
            c = mkCommon system;
            inherit
              (c)
              pkgs
              craneLib
              rustToolchain
              cross
              cargoConfig
              src
              testSrc
              deps
              sorrel
              commonArgs
              cargoArtifacts
              plinthProject
              sorters
              ;
            treefmtEval = inputs.treefmt-nix.lib.evalModule pkgs (import ./nix/treefmt.nix {rustfmtPackage = rustToolchain;});
            pre-commit-check = inputs.git-hooks.lib.${system}.run {
              src = ./.;
              hooks = import ./nix/pre-commit.nix {
                inherit pkgs;
                treefmtWrapper = treefmtEval.config.build.wrapper;
                inherit rustToolchain;
              };
            };
          in {
            checks =
              (import ./nix/checks.nix {
                inherit pkgs craneLib commonArgs cargoArtifacts sorrel testSrc;
                inherit (deps) runtimeLibs;
                hmModule = self.homeManagerModules.default;
              })
              // {
                formatting = treefmtEval.config.build.check self;
                nwb-export-assets = pkgs.runCommand "nwb-export-assets" {} ''
                  test -f ${src}/crates/sorrel-data/src/nwb_metrics.tsv
                  test -f ${src}/crates/sorrel-io/src/nwb_schema/core/2.11.0/namespace.json
                  touch "$out"
                '';
              }
              // pkgs.lib.optionalAttrs (system == "x86_64-linux") {
                # The crate's [package.metadata.binstall] must match the release
                # bundle's archives (bin-dir included), and every archive has to
                # ship every [[bin]] without required-features.
                binstall-metadata = harbor-rs.lib.mkBinstallCheck {
                  inherit pkgs;
                  bundle = self.packages.${system}.release-bundle;
                  cargoToml = ./crates/sorrel/Cargo.toml;
                };
                # sorrel-remote's sorrel-relay ships in the same archives.
                binstall-metadata-sorrel-remote = harbor-rs.lib.mkBinstallCheck {
                  inherit pkgs;
                  bundle = self.packages.${system}.release-bundle;
                  cargoToml = ./crates/sorrel-remote/Cargo.toml;
                };
              };

            devShells =
              (import ./nix/devshell.nix {
                inherit pkgs harbor-rs craneLib cross cargoConfig deps plinthProject;
                checks = self.checks.${system};
                preCommitEnabledPackages = pre-commit-check.enabledPackages;
                inherit (pre-commit-check) shellHook;
              })
              // sorters.devShells;

            formatter = treefmtEval.config.build.wrapper;
          };
        };
      };

      partitionedAttrs = {
        checks = "dev";
        devShells = "dev";
        formatter = "dev";
      };
    };
}
