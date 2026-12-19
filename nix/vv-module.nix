{ self }:
{
  config,
  lib,
  pkgs,
  ...
}:

let
  cfg = config.programs.vv;
  format = pkgs.formats.toml { };

  defaults = lib.filterAttrs (_: value: value != null) cfg.defaults;

  commandArg = arg: if builtins.isString arg then arg else lib.getExe arg;

  converters = map (
    rule:
    lib.filterAttrs (_: value: value != null) {
      inherit (rule)
        ext
        timeout_ms
        max_output
        background
        ;
      command = map commandArg rule.command;
    }
  ) cfg.converters;

  settings =
    lib.optionalAttrs (defaults != { }) { inherit defaults; }
    // lib.optionalAttrs (converters != [ ]) { convert = converters; };
in
{
  options.programs.vv = {
    enable = lib.mkEnableOption "versatile-viewer";

    package =
      lib.mkPackageOption
        # `mkPackageOption` resolves the default from the package set it receives,
        # while this package comes from the flake's own output.
        { default = self.packages.${pkgs.stdenv.hostPlatform.system}.default; }
        "versatile-viewer"
        {
          default = [ "default" ];
          pkgsText = "inputs.versatile-viewer.packages.\${pkgs.stdenv.hostPlatform.system}";
        };

    defaults = lib.mkOption {
      default = { };
      description = "Default limits written to `/etc/xdg/vv/converters.toml`.";
      type = lib.types.submodule {
        options = {
          slots = lib.mkOption {
            type = lib.types.nullOr lib.types.ints.positive;
            default = null;
            description = "Conversions that run at one time.";
          };
          timeout_ms = lib.mkOption {
            type = lib.types.nullOr lib.types.ints.positive;
            default = null;
            description = "Wall clock of one conversion in milliseconds.";
          };
          max_output = lib.mkOption {
            type = lib.types.nullOr lib.types.ints.positive;
            default = null;
            description = "Bytes a converter may write to stdout.";
          };
        };
      };
    };

    converters = lib.mkOption {
      default = [ ];
      description = "Converter rules written to `/etc/xdg/vv/converters.toml`.";
      type = lib.types.listOf (
        lib.types.submodule {
          options = {
            ext = lib.mkOption {
              type = lib.types.nonEmptyListOf (
                lib.types.addCheck lib.types.nonEmptyStr (
                  ext:
                  let
                    rest = builtins.head (builtins.match "\\.*(.*)" ext);
                  in
                  lib.strings.trim rest != ""
                )
              );
              description = "Extensions the rule claims, without the dot.";
              example = [
                "mmd"
                "mermaid"
              ];
            };
            command = lib.mkOption {
              type =
                lib.types.addCheck (lib.types.nonEmptyListOf (lib.types.either lib.types.str lib.types.package))
                  (
                    command:
                    let
                      first = builtins.head command;
                    in
                    !(builtins.isString first) || lib.strings.trim first != ""
                  );
              description = "Program argv. String elements stay as written and package elements resolve through `lib.getExe`.";
              example = [
                "merman-cli"
                "render"
                "-"
              ];
            };
            timeout_ms = lib.mkOption {
              type = lib.types.nullOr lib.types.ints.positive;
              default = null;
              description = "Wall clock of this conversion in milliseconds.";
            };
            max_output = lib.mkOption {
              type = lib.types.nullOr lib.types.ints.positive;
              default = null;
              description = "Bytes this converter may write to stdout.";
            };
            background = lib.mkOption {
              type = lib.types.nullOr (lib.types.strMatching "#([0-9a-fA-F]{6}|[0-9a-fA-F]{8})");
              default = null;
              description = "Paper color under the paints, `#rrggbb` or `#rrggbbaa`.";
              example = "#ffffff";
            };
          };
        }
      );
    };
  };

  config = lib.mkIf cfg.enable {
    environment.systemPackages = [ cfg.package ];
    # Map labels resolve the OpenMapTiles style's Noto Sans stack from the host.
    fonts.packages = [ pkgs.noto-fonts ];

    environment.etc."xdg/vv/converters.toml".source = format.generate "vv-converters.toml" settings;
  };
}
