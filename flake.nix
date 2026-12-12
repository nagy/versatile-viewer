{
  description = "A fast image viewer. nsxiv meets mpv. JPEG XL first-class.";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-parts.url = "github:hercules-ci/flake-parts";
    # Passed to the house Rust part, which never pins a crane of its own.
    crane.url = "github:ipetkov/crane";
    treefmt-nix = {
      url = "github:numtide/treefmt-nix";
      # One nixpkgs closure: the formatter shares our package set.
      inputs.nixpkgs.follows = "nixpkgs";
    };
    # The house Rust build, crate docs, test check, clippy gate and formatter.
    common.url = "github:nagy/common";
  };

  outputs =
    inputs@{
      flake-parts,
      crane,
      treefmt-nix,
      common,
      ...
    }:
    flake-parts.lib.mkFlake { inherit inputs; } {
      imports = [
        treefmt-nix.flakeModule
        common.flakeModules.treefmt
        common.flakeModules.rust
      ];

      systems = [ "x86_64-linux" ];

      perSystem =
        { pkgs, lib, ... }:
        let
          # The system libraries the binary loads at runtime.
          #
          # Every decoder is pure Rust, so nothing compiles C here.
          # winit opens the X11 libraries with `dlopen` as well, and wgpu
          # opens `libvulkan.so.1` the same way, so the two families stay
          # dependencies of the build and of the rpath.
          # The Vulkan driver itself is the host's: the loader reads the ICD
          # manifests of the machine (/run/opengl-driver on NixOS).
          # `libgcc_s` is a real DT_NEEDED dependency of the binary (unwinding),
          # so the patchelf step needs it at build time.
          libInputs = [
            pkgs.libx11
            pkgs.libxcb
            pkgs.libxkbcommon
            pkgs.libxi
            pkgs.libxrandr
            pkgs.libxfixes
            pkgs.libxcursor
            pkgs.vulkan-loader
            pkgs.stdenv.cc.cc.lib
          ];

          # The environment every derivation and the devshell reads.
          #
          # No CMake, no clang and no pkg-config: nothing here compiles C.
          # mold links the viewer binary and the ten test binaries of the
          # workspace: every worker builds in parallel and the linker runs
          # alone at the end of each crate, so the linker is the tail of the
          # build.
          # `RUSTFLAGS` names the linker for every cargo invocation, so the
          # package, the checks and the devshell agree on one flag set and
          # reuse one artifact set.
          # The part joins this flag in front of the rpath it derives, so a
          # `cargo build` in the devshell bakes the library paths into the
          # binary and finds the `dlopen`ed ones from its own RUNPATH.
          # `LD_LIBRARY_PATH` still rides here, because the sandboxed test
          # binaries link without that rpath.
          # The rest is for the headless GPU paints, which run in the test
          # check: lavapipe is a software Vulkan driver, so it needs no GPU, no
          # device node and no display, and the loader reads the ICD manifest
          # that `VK_DRIVER_FILES` names. `VV_GPU_REQUIRED` makes a missing
          # adapter fail the run instead of skipping every paint.
          # A host reads its own font set, and a converted SVG measures its
          # text with one, so the gate pins one face instead of none.
          env = {
            RUSTFLAGS = "-C link-arg=-fuse-ld=mold";
            LD_LIBRARY_PATH = lib.makeLibraryPath libInputs;
            VK_DRIVER_FILES = "${pkgs.mesa}/share/vulkan/icd.d/lvp_icd.x86_64.json";
            VV_GPU_REQUIRED = "1";
            FONTCONFIG_FILE = "${pkgs.makeFontsConf {
              fontDirectories = [ pkgs.dejavu_fonts ];
            }}";
          };
        in
        {
          # Every crate is a member, because each one gets its own dependency
          # derivation and its own packages, checks and docs: cargo
          # fingerprints dependencies per invocation, so one shared derivation
          # would recompile the whole graph inside every target.
          # `checks.workspace-members` compares this list against the workspace
          # cargo reports, so a member added to `crates/` and not here fails the
          # gate instead of losing its tests silently.
          # `vv-cli` backs `packages.default` and `apps.default`, and `vv` is
          # the one binary the workspace installs.
          nagy.rust = {
            enable = true;
            src = ./.;
            craneLib = crane.mkLib pkgs;

            members = {
              vv-cache = ./crates/vv-cache/Cargo.toml;
              vv-cli = ./crates/vv-cli/Cargo.toml;
              vv-core = ./crates/vv-core/Cargo.toml;
              vv-gpu = ./crates/vv-gpu/Cargo.toml;
              vv-mcp = ./crates/vv-mcp/Cargo.toml;
              vv-pixels = ./crates/vv-pixels/Cargo.toml;
              vv-source = ./crates/vv-source/Cargo.toml;
              vv-view = ./crates/vv-view/Cargo.toml;
            };

            primary = "vv-cli";
            bin = "vv";

            buildInputs = libInputs;
            nativeBuildInputs = [ pkgs.mold ];

            # wgpu and winit open their libraries at runtime, so none of them
            # sits in DT_NEEDED.
            # Nix's fixup step shrinks RUNPATH down to only the DT_NEEDED
            # libraries.
            # autoPatchelfHook runs after that shrink, so the appended paths
            # survive into the final DT_RUNPATH.
            # The binary is then self-contained, and the Vulkan driver still
            # comes from the host.
            linkRunpath = true;

            inherit env;

            # The test check of `vv-cli` runs the whole suite, so the package
            # build repeats nothing.
            testInPackage = false;

            # The paints are `#[ignore]`d, because a plain `cargo test` of a
            # host with no display has no adapter, so the second run names them.
            # It builds nothing: the suite already linked that binary.
            extraCheckCommands.vv-cli = ''
              cargoWithProfile test -p vv-cli --locked --test gpu_offscreen -- --ignored
            '';
          };
        };
    };
}
