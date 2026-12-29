{
  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";

  outputs =
    { nixpkgs, ... }:
    let
      pkgs = nixpkgs.legacyPackages.x86_64-linux;
    in
    {
      devShells.x86_64-linux.default = pkgs.mkShell {
        packages = [
          pkgs.python314
          pkgs.uv
          pkgs.p7zip
        ];
        UV_PYTHON_DOWNLOADS = "never";
        UV_PYTHON = "${pkgs.python314}/bin/python";
        # PyPI の numpy wheel が libstdc++.so.6 を要求する
        LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [ pkgs.stdenv.cc.cc.lib ];
      };
    };
}
