# Home Manager module: `programs.sorrel.enable` installs Sorrel (and its
# menu entry, which the package ships).
self: {
  config,
  lib,
  pkgs,
  ...
}: let
  cfg = config.programs.sorrel;
  package =
    if cfg.sorterEnv == null
    then cfg.package
    else let
      python = "${cfg.sorterEnv}/bin/python";
    in
      pkgs.symlinkJoin {
        name = "sorrel-with-sorter-env";
        paths = [cfg.package];
        nativeBuildInputs = [pkgs.makeWrapper];
        inherit (cfg.package) meta;
        postBuild = ''
          wrapProgram "$out/bin/sorrel" \
            --set-default SORREL_SORTER_PYTHON ${lib.escapeShellArg python} \
            --set-default SORREL_PYTHON ${lib.escapeShellArg python}
        '';
      };
in {
  options.programs.sorrel = {
    enable = lib.mkEnableOption "Sorrel, the spike-sorting curation GUI";
    package = lib.mkOption {
      type = lib.types.package;
      default = self.packages.${pkgs.stdenv.hostPlatform.system}.sorrel;
      defaultText = lib.literalExpression "sorrel.packages.\${system}.sorrel";
      description = "The Sorrel package to install.";
    };
    sorterEnv = lib.mkOption {
      type = lib.types.nullOr lib.types.package;
      default = null;
      example = lib.literalExpression "sorrel.packages.\${system}.lupin-cuda";
      description = "Python environment for Sorrel's sorter subprocesses. Must provide bin/python.";
    };
  };

  config = lib.mkIf cfg.enable {
    home.packages = [package];
  };
}
