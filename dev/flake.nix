{
  description = "Sorrel development inputs (formatter and pre-commit hooks)";

  inputs = {
    nixpkgs-dev.url = "github:NixOS/nixpkgs/nixpkgs-unstable";

    treefmt-nix = {
      url = "github:numtide/treefmt-nix";
      inputs.nixpkgs.follows = "nixpkgs-dev";
    };

    git-hooks = {
      url = "github:cachix/git-hooks.nix";
      inputs.nixpkgs.follows = "nixpkgs-dev";
    };
  };

  outputs = _: {};
}
