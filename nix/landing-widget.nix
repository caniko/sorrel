{
  pkgs,
  harbor-rs,
  src,
}: let
  inherit (harbor-rs.lib.mkWasmToolchain {inherit pkgs;}) craneLib;
  bindgen =
    (harbor-rs.lib.resolveWasmBindgenCli {
      inherit (pkgs) lib;
      inherit pkgs;
      cargoLock = ../Cargo.lock;
    }).package;
  args = {
    inherit src;
    pname = "sorrel-landing-widget";
    version = (builtins.fromTOML (builtins.readFile ../Cargo.toml)).workspace.package.version;
    strictDeps = true;
    doCheck = false;
    CARGO_BUILD_TARGET = "wasm32-unknown-unknown";
    cargoExtraArgs = "-p sorrel-wasm-demo --lib";
  };
in
  craneLib.mkCargoDerivation (args
    // {
      cargoArtifacts = craneLib.buildDepsOnly args;
      doInstallCargoArtifacts = false;
      nativeBuildInputs = [bindgen pkgs.binaryen pkgs.brotli];
      buildPhaseCargoCommand = "cargoWithProfile build --locked $cargoExtraArgs";
      installPhaseCommand = ''
        mkdir -p "$out"
        wasm-bindgen --target web --no-typescript --out-dir "$out" --out-name sorrel_wasm_demo \
          "''${CARGO_TARGET_DIR:-target}/wasm32-unknown-unknown/release/sorrel_wasm_demo.wasm"
        wasm-opt -Oz "$out/sorrel_wasm_demo_bg.wasm" -o optimized.wasm
        mv optimized.wasm "$out/sorrel_wasm_demo_bg.wasm"
        install -m644 crates/sorrel-wasm-demo/web/index.js "$out/index.js"

        raw_total=0
        br_total=0
        for name in index.js sorrel_wasm_demo.js sorrel_wasm_demo_bg.wasm; do
          test -s "$out/$name"
          raw=$(wc -c < "$out/$name")
          brotli -q 11 -c "$out/$name" > bundle.br
          br=$(wc -c < bundle.br)
          echo "$name: $raw raw bytes, $br Brotli bytes"
          raw_total=$((raw_total + raw))
          br_total=$((br_total + br))
        done
        echo "Bundle: $raw_total raw bytes, $br_total Brotli bytes"
        if (( br_total > 1258291 )); then
          echo "Widget exceeds the 1.2 MiB Brotli budget" >&2
          exit 1
        fi
      '';
    })
