{
  pkgs,
  system,
  spikeinterface,
}:
if !(spikeinterface ? lib && spikeinterface.lib ? ${system} && spikeinterface.lib.${system} ? mkEnv)
then {
  packages = {};
  devShells = {};
}
else let
  inherit (pkgs) lib;
  inherit (spikeinterface.lib.${system}) mkEnv;
  upstreamPackages = spikeinterface.packages.${system} or {};
  linux = system == "x86_64-linux";
  supported = names: builtins.filter (name: builtins.hasAttr name upstreamPackages) names;
  # Upstream publishes output names rather than an availableExtras API.
  backends = builtins.filter (backend: upstreamPackages ? "lupin-${backend}") (
    ["cpu"] ++ lib.optionals linux ["amd" "nvidia"] ++ lib.optional (system == "aarch64-darwin") "mps"
  );
  torchSorters = supported ["kilosort4" "tridesclous2" "vanillasort"];
  cpuSorters = supported ["mountainsort5" "simple" "spykingcircus2"];
  sorterExtras = torchSorters ++ cpuSorters;

  mkSorter = name: extras: backend:
    mkEnv {
      name = "sorrel-${name}";
      extras = extras ++ ["nwb"] ++ backend;
    };
  mkBackends = prefix: extras:
    lib.listToAttrs (map (backend: let
      name = "${prefix}-${backend}";
    in
      lib.nameValuePair name (mkSorter name extras [backend]))
    backends);
  mkIndividual = sorter: suffix: backend: let
    name = "${sorter}-${suffix}";
  in
    lib.nameValuePair name (mkSorter name [sorter] backend);

  environments =
    mkBackends "lupin" ["lupin"]
    // lib.optionalAttrs (sorterExtras != []) (mkBackends "sorters" (["lupin"] ++ sorterExtras))
    // lib.optionalAttrs linux (lib.listToAttrs (
      map (sorter: mkIndividual sorter "cpu" ["cpu"]) torchSorters
      ++ map (sorter: mkIndividual sorter "cpu" []) cpuSorters
      ++ lib.optionals (builtins.elem "nvidia" backends) (map (sorter: mkIndividual sorter "cuda" ["nvidia"]) (supported ["kilosort4" "vanillasort"]))
    ));
  aliases = {
    lupin-rocm = "lupin-amd";
    lupin-cuda = "lupin-nvidia";
    sorters-rocm = "sorters-amd";
    sorters-cuda = "sorters-nvidia";
  };
  withAliases = attrs:
    attrs // lib.mapAttrs (_: target: attrs.${target}) (lib.filterAttrs (_: target: builtins.hasAttr target attrs) aliases);
  mkShell = name: env:
    pkgs.mkShellNoCC {
      name = "sorrel-${name}";
      packages = [env];
      shellHook = ''
        export SORREL_SORTER_PYTHON="${env}/bin/python"
        export SORREL_PYTHON="''${SORREL_PYTHON:-$SORREL_SORTER_PYTHON}"
      '';
    };
in {
  packages = withAliases environments;
  devShells = withAliases (lib.mapAttrs mkShell environments);
}
