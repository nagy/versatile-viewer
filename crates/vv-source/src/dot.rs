//! Graphviz sources: a `.dot` or a `.gv` file, laid out into an SVG document.
//!
//! The DOT language is the one format Graphviz reads, so one rule covers both
//! suffixes.
//! `oxidot` lays the graph out in Rust with no dependency, and a host without
//! it falls back to the Graphviz `dot` binary, so the same file opens either
//! way.
//!
//! Both programs read the source on stdin and write the SVG document on
//! stdout, so the rule runs through [`crate::convert`] like any converter: same
//! slots, same clock, same output cap, and same cache entry.
//! The program that runs lands in the argv, so the cache key keeps the answer
//! of one program apart from the answer of the other.
//!
//! [`rules`] is the rule this build ships, and the table of this process
//! appends it after the rules of the config, so a `[[convert]]` table that
//! claims `dot` wins.

use std::path::{Path, PathBuf};

use crate::convert::Rule;

/// The layout program this build prefers.
const OXIDOT: &str = "oxidot";

/// The program a host without [`OXIDOT`] falls back to.
const GRAPHVIZ_DOT: &str = "dot";

/// The programs to look for, in the order they are tried.
const CANDIDATES: [&str; 2] = [OXIDOT, GRAPHVIZ_DOT];

/// The extensions the rule claims.
const EXTENSIONS: [&str; 2] = ["dot", "gv"];

/// The output flag of both programs: an SVG document on stdout.
const FLAG: &str = "-Tsvg";

/// The rules this build ships for the DOT language.
#[must_use]
pub fn rules() -> Vec<Rule> {
    let program = program();
    // Which program lays the graph out changes the picture, so a graph that
    // differs from Graphviz names it at startup.
    tracing::info!(program, "graphviz layout program");
    vec![Rule::builtin(&EXTENSIONS, &[program, FLAG])]
}

/// The layout program to run: [`OXIDOT`] when `PATH` holds it, else
/// [`GRAPHVIZ_DOT`], else [`OXIDOT`] again.
///
/// The choice is made once, when the table of this process builds, so a host
/// that installs a program later restarts the viewer.
/// Naming [`OXIDOT`] when neither one resolves keeps the error of the open
/// naming the program the user is meant to install.
fn program() -> &'static str {
    let dirs: Vec<PathBuf> = std::env::var_os("PATH")
        .map_or_else(Vec::new, |path| std::env::split_paths(&path).collect());
    chosen(&CANDIDATES, &dirs).unwrap_or(OXIDOT)
}

/// The first program of `candidates` that resolves.
fn chosen<'a>(candidates: &[&'a str], dirs: &[PathBuf]) -> Option<&'a str> {
    candidates
        .iter()
        .copied()
        .find(|program| resolves(dirs, program))
}

/// Whether `program` resolves: a name that carries a separator is a path and
/// is checked where it stands, and a bare name is looked up in `dirs`.
fn resolves(dirs: &[PathBuf], program: &str) -> bool {
    if program.contains('/') {
        return executable(Path::new(program));
    }
    dirs.iter().any(|dir| executable(&dir.join(program)))
}

/// Whether `path` is an executable file.
fn executable(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt as _;
    std::fs::metadata(path)
        .is_ok_and(|meta| meta.is_file() && meta.permissions().mode() & 0o111 != 0)
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use tempfile::TempDir;

    use super::*;
    use crate::{convert::Converters, surface::View};

    /// A red rectangle on a transparent page.
    const SVG: &str = r##"<svg xmlns="http://www.w3.org/2000/svg" width="100" height="50"><rect width="100" height="50" fill="#ff0000"/></svg>"##;

    // The two program names the tests use. They are literals, because the
    // flake bakes a store path into `GRAPHVIZ_DOT` and no test may follow it
    // there.
    const NAME: &str = "oxidot";
    const OTHER: &str = "dot";

    /// Write an executable shell script into `dir`.
    fn script(dir: &TempDir, name: &str, body: &str) -> PathBuf {
        use std::os::unix::fs::PermissionsExt as _;
        let path = dir.path().join(name);
        std::fs::write(&path, format!("#!/bin/sh\n{body}\n")).expect("write the script");
        let mut perms = std::fs::metadata(&path).expect("stat").permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&path, perms).expect("chmod the script");
        path
    }

    #[test]
    fn the_built_in_rule_claims_a_graphviz_source() {
        let table = Converters::builtin();
        assert!(table.claims(Path::new("graph.dot")));
        assert!(table.claims(Path::new("GRAPH.GV")));
        assert!(table.claims(Path::new("a/b/graph.gv")));
        // The rule claims two suffixes and nothing that merely starts with one.
        assert!(!table.claims(Path::new("graph.dotx")));
        assert!(!table.claims(Path::new("graph.png")));
        assert!(!table.claims(Path::new("dot")));
    }

    #[test]
    fn the_preferred_program_wins_and_the_fallback_takes_over() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let dirs = vec![dir.path().to_path_buf()];
        let names = [NAME, OTHER];
        assert_eq!(chosen(&names, &dirs), None, "an empty directory");
        script(&dir, OTHER, "true");
        assert_eq!(
            chosen(&names, &dirs),
            Some(OTHER),
            "no oxidot, so the Graphviz binary answers"
        );
        script(&dir, NAME, "true");
        assert_eq!(
            chosen(&names, &dirs),
            Some(NAME),
            "oxidot wins once it resolves"
        );
    }

    #[test]
    fn a_file_without_the_execute_bit_is_no_program() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let dirs = vec![dir.path().to_path_buf()];
        std::fs::write(dir.path().join(NAME), "not a program").expect("write the file");
        assert!(!resolves(&dirs, NAME));
        // A directory of that name is no program either.
        std::fs::create_dir(dir.path().join(OTHER)).expect("make the directory");
        assert!(!resolves(&dirs, OTHER));
    }

    #[test]
    fn a_program_that_carries_a_path_resolves_where_it_stands() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let program = script(&dir, NAME, "true");
        let path = program.to_str().expect("a UTF-8 path");
        // The flake substitutes such a path for the Graphviz binary, so it
        // resolves with no `PATH` entry at all.
        assert!(resolves(&[], path));
        assert!(!resolves(&[], &format!("{path}.missing")));
    }

    #[test]
    fn the_rule_converts_and_the_second_open_reads_the_cache() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let program = script(&dir, NAME, &format!("cat > /dev/null\nprintf '%s' '{SVG}'"));
        let command = program.to_str().expect("a UTF-8 path");
        let table = Converters::from_rules(vec![Rule::builtin(&EXTENSIONS, &[command, FLAG])], 2)
            .with_cache_dir(dir.path());
        let path = dir.path().join("graph.dot");
        std::fs::write(&path, "digraph { a -> b }\n").expect("write the source");
        let base = table
            .open(&path)
            .expect("the converted graph")
            .render(View::whole(0, 1.0))
            .expect("the base raster");
        assert_eq!(&base.as_rgba()[..4], &[255, 0, 0, 255]);
        // The program is gone, so only the cached answer can open the file.
        std::fs::remove_file(&program).expect("remove the program");
        assert_eq!(
            table.open(&path).expect("the cached answer").plane_count(),
            1
        );
    }
}
