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
      self,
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

      # The module writes configured rules under `/etc/xdg`, which the reader
      # searches before the built-in rules.
      flake.nixosModules.default = import ./nix/vv-module.nix { inherit self; };

      systems = [ "x86_64-linux" ];

      perSystem =
        { pkgs, lib, ... }:
        let
          # The system libraries the binary loads at runtime.
          #
          # Every decoder is pure Rust, but winit opens the X11 libraries and wgpu
          # opens `libvulkan.so.1` with `dlopen`, so both families stay dependencies
          # of the build and of the rpath; the Vulkan driver itself is the host's.
          # `libgcc_s` is a real DT_NEEDED entry, so patchelf needs it at build time.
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

          # The fallback style is the upstream OSM OpenMapTiles style, built
          # from the pinned source tree: the header and every layer snippet are
          # merged by `order`, with the upstream center/zoom stripped so the
          # PMTiles archive keeps its own opening view. A dark naysayer variant
          # recolors the merged style through `nix/vv-dark-style.jq`; both live
          # beside the upstream license. The fetched tree is replaced by those
          # styles; the build bakes both paths in through `option_env!`, so an
          # explicit `--style` or archive sidecar still wins and the binary reads
          # the styles without embedding their bytes.
          openmaptilesStyle = pkgs.fetchFromGitHub {
            owner = "openmaptiles";
            repo = "openmaptiles";
            rev = "2926ede4962a867088218c10f7c00ad1537b259b";
            name = "vv-default-style";
            hash = "sha256-uOlB+5CLAxwSaTRCmjqzAdkjvOdz8MgZgB315dwxnDo=";
            postFetch = ''
              ${pkgs.jq}/bin/jq -s '
                .[0] as $header
                | ([.[1:][] | .layers[]] | sort_by(.order // 0) | map(del(.order))) as $layers
                | $header
                | del(.center, .zoom)
                | .layers = ((.layers // []) + $layers)
              ' "$out/style/style-header.json" "$out"/layers/*/style.json > "$TMPDIR/vv-default-style.json"
              ${pkgs.jq}/bin/jq -f ${./nix/vv-dark-style.jq} "$TMPDIR/vv-default-style.json" > "$TMPDIR/vv-naysayer-dark.style.json"
              cp "$out/LICENSE.md" "$TMPDIR/OPENMAPTILES-LICENSE.md"
              rm -rf "$out"
              mkdir -p "$out"
              mv "$TMPDIR/vv-default-style.json" "$out/style.json"
              mv "$TMPDIR/vv-naysayer-dark.style.json" "$out/naysayer-dark.style.json"
              mv "$TMPDIR/OPENMAPTILES-LICENSE.md" "$out/OPENMAPTILES-LICENSE.md"
            '';
          };
          defaultStyle = "${openmaptilesStyle}/style.json";
          darkStyle = "${openmaptilesStyle}/naysayer-dark.style.json";

          # The low-zoom world backdrop is Natural Earth 1:110m, public domain.
          # A sparse checkout pulls only the three GeoJSON layers the packer
          # reads; the derivation turns them into one small blob so the runtime
          # closure carries neither the source tree nor Python. The build bakes
          # the blob path in through `option_env!`, so a direct source build
          # reads the same variable when the devshell or caller sets it.
          naturalEarth = pkgs.fetchFromGitHub {
            owner = "nvkelso";
            repo = "natural-earth-vector";
            tag = "v5.1.2";
            hash = "sha256-t5EdOk1rQ0euu96DaWpc4fYN1Cr0ooDAsF3aQ9q+vDI=";
            sparseCheckout = [
              "/geojson/ne_110m_land.geojson"
              "/geojson/ne_110m_admin_0_boundary_lines_land.geojson"
              "/geojson/ne_110m_admin_0_countries.geojson"
            ];
            nonConeMode = true;
          };
          worldData = pkgs.stdenvNoCC.mkDerivation (finalAttrs: {
            pname = "vv-world-data";
            version = "5.1.2";
            dontUnpack = true;
            nativeBuildInputs = [ pkgs.python3 ];
            buildPhase = ''
              runHook preBuild
              python3 ${./nix/vv-world-data.py} \
                ${naturalEarth}/geojson/ne_110m_land.geojson \
                ${naturalEarth}/geojson/ne_110m_admin_0_boundary_lines_land.geojson \
                ${naturalEarth}/geojson/ne_110m_admin_0_countries.geojson \
                ${finalAttrs.pname}.bin
              runHook postBuild
            '';
            installPhase = ''
              runHook preInstall
              install -Dm644 ${finalAttrs.pname}.bin $out/world.bin
              runHook postInstall
            '';
          });

          # The environment every derivation and the devshell reads.
          #
          # No CMake, no clang and no pkg-config: nothing here compiles C. mold
          # links the binary and the test binaries, and `RUSTFLAGS` names it for
          # every cargo invocation, so one artifact set serves the package, the
          # checks and the shell. The house part joins its rpath flags in front of
          # this string, and `LD_LIBRARY_PATH` stays for the sandboxed test
          # binaries, which link without that rpath.
          # The rest runs the headless GPU paints inside the test check: lavapipe is
          # a software Vulkan driver, so it needs no GPU, no device node and no
          # display, the loader reads the manifest `VK_DRIVER_FILES` names, and
          # `VV_GPU_REQUIRED` turns a missing adapter into a failure. The font
          # config pins one face, because a converted SVG measures its text with it.
          env = {
            RUSTFLAGS = "-C link-arg=-fuse-ld=mold";
            LD_LIBRARY_PATH = lib.makeLibraryPath libInputs;
            VK_DRIVER_FILES = "${pkgs.mesa}/share/vulkan/icd.d/lvp_icd.x86_64.json";
            VV_GPU_REQUIRED = "1";
            VV_DEFAULT_STYLE = "${defaultStyle}";
            VV_DEFAULT_DARK_STYLE = "${darkStyle}";
            VV_WORLD_DATA = "${worldData}/world.bin";
            FONTCONFIG_FILE = "${pkgs.makeFontsConf {
              fontDirectories = [ pkgs.dejavu_fonts ];
            }}";
          };
        in
        {
          # The module must generate a system table the reader parses, with limits
          # and rule fields carried through.
          checks.vv-nixos-module =
            let
              evaluated = inputs.nixpkgs.lib.nixosSystem {
                system = "x86_64-linux";
                modules = [
                  self.nixosModules.default
                  ({ pkgs, ... }: {
                    system.stateVersion = "25.11";
                    programs.vv = {
                      enable = true;
                      package = pkgs.writeShellScriptBin "vv" "exit 0";
                      defaults.slots = 2;
                      converters = [
                        {
                          ext = [
                            "mmd"
                            "mermaid"
                          ];
                          command = [
                            "merman-cli"
                            "render"
                            "-"
                          ];
                          background = "#ffffff";
                        }
                        {
                          ext = [ "typ" ];
                          command = [
                            pkgs.typst
                            "compile"
                            "--format"
                            "pdf"
                            "-"
                            "/dev/stdout"
                          ];
                          timeout_ms = 30000;
                        }
                      ];
                    };
                  })
                ];
              };
              config = evaluated.config.environment.etc."xdg/vv/converters.toml".source;
              hasNoto = lib.any (
                package: lib.hasPrefix "noto-fonts" (package.name or "")
              ) evaluated.config.fonts.packages;
            in
            assert hasNoto;
            pkgs.runCommand "vv-nixos-module-check" { } ''
              grep -F 'slots = 2' ${config}
              grep -F 'background = "#ffffff"' ${config}
              grep -F 'timeout_ms = 30000' ${config}
              grep -F 'ext = ["mmd", "mermaid"]' ${config}
              grep -F '/bin/typst' ${config}
              touch $out
            '';

          # One member per crate: cargo fingerprints dependencies per invocation, so
          # each package and docs target gets its own release dependency derivation.
          # The workspace checks run once over `--workspace` and share one dev cache,
          # and `checks.workspace-members` fails the gate when this list drifts from
          # the workspace. `vv-cli` backs `packages.default`.
          nagy.rust = {
            enable = true;
            src = ./.;
            craneLib = crane.mkLib pkgs;

            # Vello 0.12 abandons a frame whose bump buffers overflow. Retry
            # with grown buffers before Cargo compiles the vendored crate; the
            # lockfile and `--locked` stay unchanged.
            cargoVendorPatches = {
              "vello-0.12.1" = [ ./nix/patches/vello-0.12.1.patch ];
              "vello_encoding-0.12.1" = [ ./nix/patches/vello_encoding-0.12.1.patch ];
            };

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

            # wgpu and winit open their libraries at runtime, so none of them sits
            # in DT_NEEDED, and Nix's fixup shrinks RUNPATH down to those.
            # autoPatchelfHook runs after that shrink and keeps the appended paths.
            linkRunpath = true;

            inherit env;

            # The workspace test check runs the suite, so the package build
            # repeats nothing and its release deps build only the binary.
            testInPackage = false;

            # The paints are `#[ignore]`d, because a host with no display has no
            # adapter, so the second run names them on the binary the suite linked.
            extraCheckCommands.vv-cli = ''
              cargoWithProfile test -p vv-cli --locked --test gpu_offscreen -- --ignored
            '';
          };
        };
    };
}
