//! Converters: an external program turns a file into an SVG document or a PDF.
//!
//! The viewer parses a few formats by itself (see
//! [`crate::surface::open_surface`]).
//! Every other format arrives through a converter: a program that reads the
//! source bytes on stdin and writes an SVG document or a PDF on stdout.
//! A rule names the extensions it claims and the argv it runs, so the viewer
//! never parses an unknown format, never links a heavy engine, and never
//! needs a rebuild for one.
//!
//! The table merges the user file `$XDG_CONFIG_HOME/vv/converters.toml` (or
//! `$HOME/.config/vv/converters.toml`), then every
//! `$XDG_CONFIG_DIRS/vv/converters.toml` in order (`/etc/xdg` by default), and
//! the built-in rules last. `VV_CONVERTERS` names one file and skips the rest.
//! A missing file is skipped, so a format of the user arrives only through a
//! rule someone writes.
//! The first rule that claims an extension wins, so a rule of the user
//! overrides a system rule and a system rule overrides a built-in one.
//! Each file's `[defaults]` fills the rules of that file, and `slots` comes
//! from the first file that names it.
//! [`crate::dot`] is the one rule this build ships: a `.dot` or `.gv` file lays
//! out through `oxidot`, or through the Graphviz `dot` binary when the host
//! holds no `oxidot`.
//! A rule of the config reads before the built-in ones, so a `[[convert]]`
//! table that claims `dot` wins.
//!
//! ```toml
//! [defaults]
//! slots = 2                # conversions that run at one time
//! timeout_ms = 15000       # wall clock of one conversion
//! max_output = 67108864    # bytes a converter may write to stdout
//!
//! [[convert]]
//! ext = ["mmd", "mermaid"]
//! command = ["merman-cli", "render", "-"]
//! background = "#ffffff"   # paper under the paints, `#rrggbb` or `#rrggbbaa`
//!
//! [[convert]]
//! ext = ["typ"]
//! command = ["typst", "compile", "--format", "pdf", "-", "/dev/stdout"]
//! timeout_ms = 30000
//! ```
//!
//! The first rule previews a Mermaid diagram with `merman-cli`, a browserless
//! renderer: it reads the source on stdin and writes the SVG document on
//! stdout.
//!
//! The second compiles a Typst document: the `typst` CLI reads the source on
//! stdin and writes a PDF on stdout, which keeps one plane per page, so the
//! document shows as the book a PDF file shows.
//!
//! The `[defaults]` table reads before every rule of the config, so a rule
//! inherits its values whatever the order of the file.
//! The built-in rule keeps the default clock and cap, and a `[[convert]]` rule
//! that names its extension is the way to give it more.
//! Three `serde` structs with `deny_unknown_fields` read the file, so an
//! unknown key is an error at every level and a rule names each inherited
//! value as an `Option` of its own.
//!
//! The command runs without a shell, so every argument stays one argument and
//! no config file reaches an interpolation.
//! It runs with the directory of the source as its working directory, so a tool
//! that resolves a relative path reads it beside the file: a Typst `#include`,
//! `#image` or `#read` works, and the CLI roots the project there.
//! The answer decides the backend: `%PDF-` bytes open as a
//! [`crate::pdf::PdfSurface`], and any other answer must parse as SVG, which the
//! vector backend paints: one parsed tree then serves the grid thumbnail, the
//! base raster and the window patch, exactly like a `.svg` file.
//! The converter runs at open time on a decode worker, so the picture costs one
//! process start and no main-thread stall.
//!
//! A browser-backed converter costs a second and hundreds of megabytes, so two
//! rules run at one time by default and the rest queue on `Slots`.
//! Every conversion has a wall clock and a stdout cap, and the child dies on
//! either, so a stuck converter can never hold a worker.
//! The conversion runs behind detached reader threads, so a grandchild that
//! keeps a pipe open can never stall the worker either: the worker takes the
//! bytes that arrived under one grace period, shared by both pipes, and it
//! drains stderr to its end so a chatty converter never meets a closed pipe.
//! A process that outlives its clock dies as a whole process group, so the
//! browser a converter started dies with it.
//!
//! The converted answer caches under the XDG cache home, keyed by the source
//! bytes and the argv, because a grid decode and an image view open the same
//! file twice (see `vv_cache::Cache`).
//! A rule change therefore invalidates every entry of that rule.
//!
//! The table lives in a process-wide [`LazyLock`], because a decode runs deep
//! inside a surface open on a worker and no owner passes a table down that
//! path.
//! A test builds a [`Converters`] of its own, so no test reads the table of the
//! user.

use std::{
    ffi::OsStr,
    fs,
    io::{Read, Write as _},
    os::unix::process::CommandExt as _,
    path::{Path, PathBuf},
    process::{Child, Command, ExitStatus, Stdio},
    sync::{Arc, Condvar, LazyLock, Mutex, MutexGuard, PoisonError},
    time::{Duration, Instant},
};

use derive_more::{Display, Error, From};
use serde::Deserialize;
use tracing::instrument;

use crate::{
    draw::Color,
    surface::{Surface, SurfaceError, VectorSurface},
};

/// The most bytes this backend reads from a source file.
///
/// A converter reads text and small binary formats, so a real file stays far
/// below this.
const MAX_SOURCE: usize = 8 * 1024 * 1024;

const DEFAULT_TIMEOUT: Duration = Duration::from_secs(15);

/// The default cap of the bytes a converter writes to stdout.
const DEFAULT_OUTPUT: usize = 64 * 1024 * 1024;

const DEFAULT_SLOTS: usize = 2;

/// The most stderr bytes kept for an error message.
const STDERR_HEAD: usize = 4096;

/// The bytes one read of a child pipe takes at a time.
const CHUNK: usize = 16 * 1024;

/// The quiet period between two polls of a converter.
const POLL: Duration = Duration::from_millis(10);

/// The most time both reader threads get after their process is gone.
///
/// One deadline covers the two pipes, so a grandchild that keeps one open
/// costs at most this period and never one period per pipe.
const GRACE: Duration = Duration::from_secs(2);

/// The starts tried while the program answers `ETXTBSY`.
const SPAWN_TRIES: u32 = 20;

/// The config file under the user config home and every system config dir.
const CONFIG: &str = "vv/converters.toml";

/// The XDG default system config directory.
const DEFAULT_CONFIG_DIRS: &str = "/etc/xdg";

/// The variable that names another config file.
const CONFIG_ENV: &str = "VV_CONVERTERS";

/// The key prefix of a cached conversion.
///
/// Bump it when the payload of an entry changes, so no old entry loads.
const KEY_VERSION: &str = "vv-converted-2";

const PDF_MAGIC: &[u8] = crate::pdf::MAGIC;

/// Why a converter table did not load.
///
/// A bad table never stops the viewer: the boundary prints this and keeps the
/// empty table.
#[derive(Debug, Display, Error, From)]
pub enum ConvertError {
    #[display("failed to read the converter config")]
    Io(#[from] std::io::Error),
    #[display("converter config is not TOML")]
    Toml(#[from] toml::de::Error),
    #[display("converter config: {_0}")]
    Config(#[error(ignore)] String),
}

/// One converter rule.
#[derive(Debug, Clone)]
pub struct Rule {
    /// The extensions the rule claims, in lower case and without the dot.
    extensions: Vec<String>,
    /// The argv of the program, where the first element is the program.
    command: Vec<String>,
    timeout: Duration,
    max_output: usize,
    /// The paper under the paints, or `None` for a tree that paints its own
    /// page.
    background: Option<Color>,
}

impl Rule {
    /// A rule of this build, under the default limits.
    ///
    /// It names no paper, because the program paints its own, and it keeps the
    /// default clock and cap, exactly like a rule that names neither.
    pub(crate) fn builtin(extensions: &[&str], command: &[&str]) -> Self {
        Self {
            extensions: extensions.iter().map(|ext| (*ext).to_owned()).collect(),
            command: command.iter().map(|arg| (*arg).to_owned()).collect(),
            timeout: DEFAULT_TIMEOUT,
            max_output: DEFAULT_OUTPUT,
            background: None,
        }
    }

    /// Whether this rule claims `ext`, which arrives in any letter case.
    fn claims(&self, ext: &str) -> bool {
        self.extensions
            .iter()
            .any(|own| own.eq_ignore_ascii_case(ext))
    }

    /// The program name, for an error message.
    fn program_name(&self) -> &str {
        self.command.first().map_or("converter", String::as_str)
    }
}

/// The conversions that run at one time.
///
/// The counter and the condvar say how many slots stay free, so a decode worker
/// waits for a free one instead of starting a browser of its own.
#[derive(Debug)]
struct Slots {
    free: Mutex<usize>,
    ready: Condvar,
}

impl Slots {
    /// `slots` conversions at one time, and at least one.
    fn new(slots: usize) -> Self {
        Self {
            free: Mutex::new(slots.max(1)),
            ready: Condvar::new(),
        }
    }

    /// Wait for a free slot.
    fn acquire(&self) -> Slot<'_> {
        let mut free = self.lock();
        while *free == 0 {
            free = self
                .ready
                .wait(free)
                .unwrap_or_else(PoisonError::into_inner);
        }
        *free -= 1;
        Slot { slots: self }
    }

    /// The counter, with a poisoned lock taken as it stands.
    fn lock(&self) -> MutexGuard<'_, usize> {
        self.free.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// One held conversion slot, released on drop.
#[derive(Debug)]
struct Slot<'a> {
    slots: &'a Slots,
}

impl Drop for Slot<'_> {
    fn drop(&mut self) {
        let mut free = self.slots.lock();
        *free += 1;
        self.slots.ready.notify_one();
    }
}

/// The converter table.
///
/// The rules of the config files come first, highest precedence first, and the
/// built-in rules follow them, so the first matching rule wins.
#[derive(Debug)]
pub struct Converters {
    /// The rules, in config order.
    rules: Vec<Rule>,
    slots: Slots,
    cache: vv_cache::Cache,
}

impl Default for Converters {
    fn default() -> Self {
        Self::builtin()
    }
}

impl Converters {
    /// The built-in rules alone, over the real cache.
    ///
    /// A missing config file answers it, and so does a config file that does
    /// not parse, so the viewer never guesses a program of the user.
    #[must_use]
    pub fn builtin() -> Self {
        Self::from_rules(Vec::new(), DEFAULT_SLOTS)
    }

    /// A table over `rules` followed by the built-in rules, at `slots`
    /// conversions at one time.
    pub(crate) fn from_rules(rules: Vec<Rule>, slots: usize) -> Self {
        let mut rules = rules;
        rules.extend(crate::dot::rules());
        Self {
            rules,
            slots: Slots::new(slots),
            cache: vv_cache::Cache::new(),
        }
    }

    /// A table over `rules` with its entries inside `dir`, for a test.
    ///
    /// The test never touches the cache of the user.
    #[cfg(test)]
    fn in_dir(rules: Vec<Rule>, dir: &Path) -> Self {
        Self::from_rules(rules, DEFAULT_SLOTS).with_cache_dir(dir)
    }

    /// Put the converted entries of this table under `dir`.
    ///
    /// A host or a test names its own directory, so a throwaway tree holds the
    /// entries and the cache of the user stays untouched.
    #[must_use]
    pub fn with_cache_dir(self, dir: &Path) -> Self {
        Self {
            cache: vv_cache::Cache::in_dir(dir),
            ..self
        }
    }

    /// Parse a config file.
    ///
    /// Every rule comes from the text, and the built-in rules follow them.
    ///
    /// # Errors
    ///
    /// The function errors when the text is not TOML, holds an unknown key, or
    /// holds a rule without an extension or without a command.
    pub fn parse(text: &str) -> Result<Self, ConvertError> {
        Ok(Self::from_parts(std::iter::once(parse_file(text)?)))
    }

    /// Merge the config files in precedence order, then append the built-in
    /// rules.
    fn from_parts(parts: impl IntoIterator<Item = ConfigPart>) -> Self {
        let mut rules = Vec::new();
        let mut slots = None;
        for part in parts {
            rules.extend(part.rules);
            if slots.is_none() {
                slots = part.slots;
            }
        }
        Self::from_rules(rules, slots.unwrap_or(DEFAULT_SLOTS))
    }

    /// Load the table from the user and system config files.
    ///
    /// A missing file is skipped, so no format of the user converts until
    /// someone writes a rule.
    ///
    /// # Errors
    ///
    /// The function errors when a file cannot be read or does not parse.
    pub fn load() -> Result<Self, ConvertError> {
        let override_path = std::env::var_os(CONFIG_ENV);
        let config_home = std::env::var_os("XDG_CONFIG_HOME");
        let home = std::env::var_os("HOME");
        let config_dirs = std::env::var_os("XDG_CONFIG_DIRS");
        let paths = lookup_paths(
            override_path.as_deref(),
            config_home.as_deref(),
            home.as_deref(),
            config_dirs.as_deref(),
        );
        Self::load_paths(&paths)
    }

    /// Load and merge the config files at `paths`, highest precedence first.
    fn load_paths(paths: &[PathBuf]) -> Result<Self, ConvertError> {
        let mut parts = Vec::new();
        for path in paths {
            let text = match fs::read_to_string(path) {
                Ok(text) => text,
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => continue,
                Err(err) => return Err(ConvertError::Io(err)),
            };
            let part = parse_file(&text)
                .map_err(|err| ConvertError::Config(format!("{}: {err}", path.display())))?;
            parts.push(part);
        }
        Ok(Self::from_parts(parts))
    }

    /// Whether a rule claims `path`.
    #[must_use]
    pub fn claims(&self, path: &Path) -> bool {
        self.rule(path).is_some()
    }

    /// The rule that claims `path`, where the first match wins.
    fn rule(&self, path: &Path) -> Option<&Rule> {
        let ext = path.extension()?.to_str()?;
        self.rules.iter().find(|rule| rule.claims(ext))
    }

    /// Convert `path` and open the answer as a surface.
    ///
    /// The conversion runs here, once, and the answer serves every later
    /// paint: a PDF keeps one plane per page, and an SVG document keeps one
    /// parsed tree.
    ///
    /// # Errors
    ///
    /// The function errors when no rule claims the file, the file cannot be
    /// read, the program fails to start, exits with a failure, writes more than
    /// its cap, or answers neither a PDF nor an SVG document.
    pub fn open(&self, path: &Path) -> Result<Box<dyn Surface>, SurfaceError> {
        let Some(rule) = self.rule(path) else {
            return Err(SurfaceError::Unsupported(format!(
                "no converter claims `{}`",
                path.display()
            )));
        };
        let source = read_source(path)?;
        let answer = self.converted(rule, &source, path.parent())?;
        surface(rule, answer)
    }

    /// The answer of `source` under `rule`, from the cache or the program.
    ///
    /// # Errors
    ///
    /// The function errors when the program fails, exits with a failure,
    /// writes more than its cap, or runs past its wall clock.
    fn converted(
        &self,
        rule: &Rule,
        source: &[u8],
        dir: Option<&Path>,
    ) -> Result<Vec<u8>, SurfaceError> {
        let key = key(rule, source);
        if let Some(bytes) = self.cache.load_converted(&key) {
            return Ok(bytes);
        }
        let bytes = self.run(rule, source, dir)?;
        // A cache failure stays silent, like `grid::store_thumb`: the picture
        // is already in hand, and a switched-off cache, a read-only cache home
        // or a spent budget is a normal setup.
        let _ = self.cache.store_converted(&key, &bytes);
        Ok(bytes)
    }

    /// Run one conversion and answer its stdout.
    ///
    /// The call holds one slot, feeds the source, bounds the output, bounds the
    /// wall clock, and reaps the child.
    ///
    /// The span carries the program, the extension and the source size, so a
    /// slow conversion names itself, and every event inside rides the span.
    ///
    /// # Errors
    ///
    /// The function errors when the program cannot start, fails, writes more
    /// than its cap, runs past its wall clock, or keeps its output open past
    /// the grace period without writing a byte.
    #[instrument(
        skip_all,
        fields(
            program = rule.program_name(),
            extensions = %rule.extensions.join(","),
            source_bytes = source.len()
        )
    )]
    fn run(&self, rule: &Rule, source: &[u8], dir: Option<&Path>) -> Result<Vec<u8>, SurfaceError> {
        let _slot = self.slots.acquire();
        let mut child = spawn(rule, dir)?;
        let stdin = child.stdin.take();
        let stdout = child.stdout.take();
        let stderr = child.stderr.take();
        // The readers share their buffer with this worker, so an answer that
        // already arrived survives a pipe that a grandchild keeps open.
        let out = Arc::new(Mutex::new(PipeBytes::default()));
        let err = Arc::new(Mutex::new(PipeBytes::default()));
        let max_output = rule.max_output;
        // Detached readers, so a grandchild that holds a pipe open can never
        // stall the decode worker: the worker takes the buffer under a grace
        // period and walks on.
        {
            let out = Arc::clone(&out);
            std::thread::spawn(move || drain_capped(stdout, max_output, &out));
        }
        {
            let err = Arc::clone(&err);
            std::thread::spawn(move || drain_head(stderr, STDERR_HEAD, &err));
        }
        let input = source.to_vec();
        std::thread::spawn(move || {
            if let Some(mut stdin) = stdin {
                let _ = stdin.write_all(&input);
            }
        });
        let status = wait(rule, &mut child)?;
        // One grace period covers both pipes, so a lingering helper costs the
        // worker one period and not two.
        let deadline = Instant::now() + GRACE;
        let stderr_text = String::from_utf8_lossy(&bytes_until(&err, deadline).bytes).into_owned();
        let answer = bytes_until(&out, deadline);
        if answer.over_cap {
            return Err(SurfaceError::Render(format!(
                "the converter `{}` wrote more than the {max_output} byte output cap",
                rule.program_name()
            )));
        }
        if !status.success() {
            return Err(SurfaceError::Render(format!(
                "{} {}: {}",
                diagnose(rule, "failed"),
                exit_note(status),
                stderr_text.trim()
            )));
        }
        tracing::debug!(answer_bytes = answer.bytes.len(), "converted");
        // A pipe that stays open past the grace period still carries the bytes
        // that arrived, because a converter often leaves a helper behind. An
        // answer cut short then fails the SVG parse, which names the cause.
        if !answer.finished && answer.bytes.is_empty() {
            return Err(SurfaceError::Render(diagnose(
                rule,
                "kept its output open past the grace period and wrote nothing",
            )));
        }
        Ok(answer.bytes)
    }
}

/// Read the source bytes of `path`, and refuse a file past [`MAX_SOURCE`].
///
/// The size check runs before the read, so a large file costs no allocation,
/// and the read itself stops one byte past the cap, so a file that grows
/// between the two still fails.
///
/// # Errors
///
/// The function errors when the file cannot be read, or is larger than
/// [`MAX_SOURCE`].
fn read_source(path: &Path) -> Result<Vec<u8>, SurfaceError> {
    let cap = u64::try_from(MAX_SOURCE).unwrap_or(u64::MAX);
    let too_large = || {
        SurfaceError::Unsupported(format!(
            "`{}` is larger than {MAX_SOURCE} bytes, the converter source cap",
            path.display()
        ))
    };
    let len = fs::metadata(path)?.len();
    if len > cap {
        return Err(too_large());
    }
    let mut bytes = Vec::with_capacity(usize::try_from(len).unwrap_or(0));
    fs::File::open(path)?
        .take(cap.saturating_add(1))
        .read_to_end(&mut bytes)?;
    if bytes.len() > MAX_SOURCE {
        return Err(too_large());
    }
    Ok(bytes)
}

/// Wrap the answer of `rule` in the surface its content calls for.
///
/// `%PDF-` bytes open as a [`crate::pdf::PdfSurface`], so a document keeps its
/// pages and the book view wraps it like a PDF file.
/// Every other answer must parse as SVG, which becomes the one plane of a
/// [`VectorSurface`], with the paper of the rule under its paints.
/// A PDF answer ignores `background`, because a page paints its own paper.
///
/// # Errors
///
/// The function errors when the answer is neither a readable PDF nor an SVG
/// document.
fn surface(rule: &Rule, answer: Vec<u8>) -> Result<Box<dyn Surface>, SurfaceError> {
    if answer.starts_with(PDF_MAGIC) {
        return Ok(Box::new(crate::pdf::PdfSurface::from_bytes(answer)?));
    }
    let text = std::str::from_utf8(&answer)
        .map_err(|_| SurfaceError::Render("the converter answered no UTF-8 text".into()))?;
    let vector = crate::svg::from_str(text).map_err(|err| {
        SurfaceError::Render(format!(
            "the converter answered neither a PDF nor an SVG document: {err}"
        ))
    })?;
    let mut surface = VectorSurface::from_vector(vector);
    if let Some(background) = rule.background {
        surface = surface.with_background(background);
    }
    Ok(Box::new(surface))
}

/// Start the program of `rule` with piped stdin, stdout and stderr.
///
/// `dir` becomes the working directory, so the program resolves a relative path
/// beside the source it converts.
///
/// A bare file name has the empty path as its parent, and no such directory
/// resolves, so the empty one falls back to the current directory.
///
/// # Errors
///
/// The function errors when the program cannot be started.
fn spawn(rule: &Rule, dir: Option<&Path>) -> Result<Child, SurfaceError> {
    let Some((program, args)) = rule.command.split_first() else {
        return Err(SurfaceError::Unsupported(
            "the converter rule holds no command".into(),
        ));
    };
    let dir = dir
        .filter(|dir| !dir.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let mut tries = 0;
    loop {
        let started = Command::new(program)
            .args(args)
            .current_dir(dir)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            // The child leads a process group of its own, so the kill of
            // `wait` reaches every helper it started (a converter often
            // drives a browser).
            .process_group(0)
            .spawn();
        match started {
            // A concurrent fork in this process holds a write handle of the
            // program for a moment, and exec then answers `ETXTBSY`. The
            // window closes at once, so a short retry wins.
            Err(err)
                if err.kind() == std::io::ErrorKind::ExecutableFileBusy && tries < SPAWN_TRIES =>
            {
                tries += 1;
                std::thread::sleep(POLL);
            }
            Err(err) => {
                return Err(SurfaceError::Unsupported(format!(
                    "cannot start the converter `{program}`: {err}"
                )));
            }
            Ok(child) => return Ok(child),
        }
    }
}

/// Wait for `child` under the wall clock of `rule`.
///
/// A process that outlives its clock dies as a whole process group ([`kill_group`])
/// and is reaped, so no zombie stays, no worker waits forever, and no helper of
/// the converter holds a browser open.
///
/// # Errors
///
/// The function errors when the wait fails or the clock runs out.
fn wait(rule: &Rule, child: &mut Child) -> Result<ExitStatus, SurfaceError> {
    let deadline = Instant::now() + rule.timeout;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => return Ok(status),
            Ok(None) if Instant::now() >= deadline => {
                kill_group(child);
                let _ = child.wait();
                return Err(SurfaceError::Render(format!(
                    "the converter `{}` ran longer than {:?}",
                    rule.program_name(),
                    rule.timeout
                )));
            }
            Ok(None) => std::thread::sleep(POLL),
            Err(err) => {
                return Err(SurfaceError::Render(format!(
                    "{}: {err}",
                    diagnose(rule, "cannot be waited for")
                )));
            }
        }
    }
}

/// Kill `child` and every process of the group its spawn created.
///
/// The spawn puts the child in a group of its own, so the negative pid of the
/// leader names the whole conversion.
/// The wait already answered `None` for this child, so its pid stays allocated
/// and the group number cannot name another process.
fn kill_group(child: &mut Child) {
    let killed = i32::try_from(child.id()).is_ok_and(|pid| {
        // SAFETY: `kill` reads no memory. The negative pid names the process
        // group that `spawn` created, which no other process holds.
        let sent = unsafe { libc::kill(-pid, libc::SIGKILL) };
        sent == 0
    });
    if !killed {
        // The group already ended, or the call failed: the direct child stays
        // the second chance, and the wait reaps it either way.
        let _ = child.kill();
    }
}

fn diagnose(rule: &Rule, reason: &str) -> String {
    format!("the converter `{}` {reason}", rule.program_name())
}

/// The exit note of `status`, for an error message.
fn exit_note(status: ExitStatus) -> String {
    match status.code() {
        Some(code) => format!("exited with code {code}"),
        None => "was killed by a signal".to_owned(),
    }
}

/// The bytes a reader thread took from one child pipe.
///
/// The reader and the worker share one value, so a buffer that already holds an
/// answer survives a pipe that never reaches its end.
#[derive(Debug, Default, Clone)]
struct PipeBytes {
    bytes: Vec<u8>,
    /// The reader reached the end of the pipe.
    finished: bool,
    /// More bytes arrived than the reader keeps.
    over_cap: bool,
}

/// Read `reader` into `shared`, keep at most `limit` bytes, and stop at the
/// first byte past it.
///
/// The call closes the pipe on a flood, so the child meets `SIGPIPE` and the
/// conversion ends instead of filling the memory.
fn drain_capped(reader: Option<impl Read>, limit: usize, shared: &Mutex<PipeBytes>) {
    let Some(mut reader) = reader else {
        lock_ignoring_poison(shared).finished = true;
        return;
    };
    let mut buf = [0u8; CHUNK];
    loop {
        match reader.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                let mut pending = lock_ignoring_poison(shared);
                let room = limit.saturating_sub(pending.bytes.len());
                let take = n.min(room);
                pending.bytes.extend_from_slice(&buf[..take]);
                if n > take {
                    pending.over_cap = true;
                    break;
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => {}
            Err(_) => break,
        }
    }
    lock_ignoring_poison(shared).finished = true;
}

/// Read `reader` to its end, and keep the first `limit` bytes in `shared`.
///
/// The call drains the whole pipe, because a closed read end kills a chatty
/// child with `SIGPIPE` before it writes its answer: a converter that logs more
/// than `limit` bytes would fail for no reason of its own.
fn drain_head(reader: Option<impl Read>, limit: usize, shared: &Mutex<PipeBytes>) {
    let Some(mut reader) = reader else {
        lock_ignoring_poison(shared).finished = true;
        return;
    };
    let mut buf = [0u8; CHUNK];
    loop {
        match reader.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                let mut pending = lock_ignoring_poison(shared);
                let room = limit.saturating_sub(pending.bytes.len());
                pending.bytes.extend_from_slice(&buf[..n.min(room)]);
            }
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => {}
            Err(_) => break,
        }
    }
    lock_ignoring_poison(shared).finished = true;
}

/// The buffer of `shared`, with a poisoned lock taken as it stands.
fn lock_ignoring_poison(shared: &Mutex<PipeBytes>) -> MutexGuard<'_, PipeBytes> {
    shared.lock().unwrap_or_else(PoisonError::into_inner)
}

fn bytes_until(shared: &Mutex<PipeBytes>, deadline: Instant) -> PipeBytes {
    loop {
        let pending = lock_ignoring_poison(shared);
        if pending.finished || Instant::now() >= deadline {
            return pending.clone();
        }
        drop(pending);
        std::thread::sleep(POLL);
    }
}

/// The config files to read, highest precedence first.
///
/// The user file comes first, then each directory in `XDG_CONFIG_DIRS`, and
/// `/etc/xdg` stands in for that variable when it is unset or empty.
fn lookup_paths(
    override_path: Option<&OsStr>,
    config_home: Option<&OsStr>,
    home: Option<&OsStr>,
    config_dirs: Option<&OsStr>,
) -> Vec<PathBuf> {
    if let Some(path) = override_path {
        return vec![PathBuf::from(path)];
    }
    let mut paths = Vec::new();
    if let Some(dir) = config_home.filter(|dir| !dir.is_empty() && Path::new(dir).is_absolute()) {
        paths.push(Path::new(dir).join(CONFIG));
    } else if let Some(home) = home.filter(|dir| !dir.is_empty()) {
        paths.push(Path::new(home).join(".config").join(CONFIG));
    }
    if let Some(dirs) = config_dirs.filter(|dirs| !dirs.is_empty()) {
        paths.extend(
            std::env::split_paths(dirs)
                .filter(|dir| dir.is_absolute())
                .map(|dir| dir.join(CONFIG)),
        );
    } else {
        paths.push(Path::new(DEFAULT_CONFIG_DIRS).join(CONFIG));
    }
    paths
}

/// The cache key of one conversion: the argv and the source bytes.
fn key(rule: &Rule, source: &[u8]) -> String {
    use sha2::{Digest as _, Sha256};
    let mut hasher = Sha256::new();
    hasher.update(KEY_VERSION);
    for arg in &rule.command {
        hasher.update(arg.as_bytes());
        hasher.update([0x1f]);
    }
    hasher.update([0x1e]);
    hasher.update(source);
    let mut key = String::with_capacity(64);
    for byte in hasher.finalize() {
        use std::fmt::Write as _;
        let _ = write!(key, "{byte:02x}");
    }
    key
}

/// One parsed config file and the slot count it states, if any.
#[derive(Debug)]
struct ConfigPart {
    rules: Vec<Rule>,
    slots: Option<usize>,
}

/// Parse one config file into its rules and optional slot count.
///
/// # Errors
///
/// The function errors when the text is not TOML, holds an unknown key, or
/// holds a rule without an extension or without a command.
fn parse_file(text: &str) -> Result<ConfigPart, ConvertError> {
    let file: ConfigFile = toml::from_str(text)?;
    let defaults = Defaults::new(file.defaults)?;
    let mut rules = Vec::with_capacity(file.convert.len());
    for rule in &file.convert {
        rules.push(Rule::new(rule, &defaults)?);
    }
    Ok(ConfigPart {
        rules,
        slots: file.defaults.slots.map(|_| defaults.slots),
    })
}

/// One config file, as the text states it.
///
/// `deny_unknown_fields` is what makes a typo an error instead of a silently
/// ignored key, and it covers every table of the file.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ConfigFile {
    /// The `[defaults]` table, which every rule inherits.
    #[serde(default)]
    defaults: DefaultsFile,
    /// The `[[convert]]` tables, in file order.
    #[serde(default, rename = "convert")]
    convert: Vec<RuleFile>,
}

/// The `[defaults]` table, as the file states it.
///
/// A count that the table does not name keeps the built-in default, so an
/// empty file and a missing file agree.
#[derive(Debug, Default, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
struct DefaultsFile {
    slots: Option<usize>,
    /// The wall clock of one conversion, in milliseconds.
    timeout_ms: Option<usize>,
    max_output: Option<usize>,
}

/// The value of `[defaults]`, which every rule inherits.
#[derive(Debug, Clone, Copy)]
struct Defaults {
    slots: usize,
    timeout: Duration,
    max_output: usize,
}

impl Default for Defaults {
    fn default() -> Self {
        Self {
            slots: DEFAULT_SLOTS,
            timeout: DEFAULT_TIMEOUT,
            max_output: DEFAULT_OUTPUT,
        }
    }
}

impl Defaults {
    /// Read the `[defaults]` table over the built-in values.
    ///
    /// # Errors
    ///
    /// The function errors when a count is zero.
    fn new(file: DefaultsFile) -> Result<Self, ConvertError> {
        let plain = Self::default();
        Ok(Self {
            slots: positive(file.slots, "slots")?.unwrap_or(plain.slots),
            timeout: millis(file.timeout_ms, "timeout_ms")?.unwrap_or(plain.timeout),
            max_output: positive(file.max_output, "max_output")?.unwrap_or(plain.max_output),
        })
    }
}

/// One `[[convert]]` table, as the file states it.
///
/// Every count stays optional, because a rule inherits the value of
/// `[defaults]` when it names none of its own.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RuleFile {
    /// The extensions the rule claims.
    ext: Vec<String>,
    /// The argv of the program, where the first element is the program.
    command: Vec<String>,
    /// The wall clock of one conversion, in milliseconds.
    timeout_ms: Option<usize>,
    max_output: Option<usize>,
    /// The paper under the paints, `#rrggbb` or `#rrggbbaa`.
    background: Option<String>,
}

impl Rule {
    /// Read one `[[convert]]` table over `defaults`.
    ///
    /// # Errors
    ///
    /// The function errors when the table names no extension, no command, or a
    /// value out of range.
    fn new(file: &RuleFile, defaults: &Defaults) -> Result<Self, ConvertError> {
        let mut extensions = Vec::with_capacity(file.ext.len());
        for ext in &file.ext {
            let ext = ext.trim_start_matches('.').trim().to_lowercase();
            if ext.is_empty() {
                return Err(ConvertError::Config(
                    "`ext` holds an empty extension".into(),
                ));
            }
            extensions.push(ext);
        }
        if extensions.is_empty() {
            return Err(ConvertError::Config(
                "a `[[convert]]` rule names no extension".into(),
            ));
        }
        if file.command.is_empty() {
            return Err(ConvertError::Config(format!(
                "the rule of `{}` names no command",
                extensions.join(", ")
            )));
        }
        Ok(Self {
            extensions,
            command: file.command.clone(),
            timeout: millis(file.timeout_ms, "timeout_ms")?.unwrap_or(defaults.timeout),
            max_output: positive(file.max_output, "max_output")?.unwrap_or(defaults.max_output),
            background: file.background.as_deref().map(color).transpose()?,
        })
    }
}

/// A count that must be one or more.
///
/// # Errors
///
/// The function errors when the value is zero.
fn positive(value: Option<usize>, key: &str) -> Result<Option<usize>, ConvertError> {
    match value {
        Some(0) => Err(ConvertError::Config(format!("`{key}` must be positive"))),
        other => Ok(other),
    }
}

/// A millisecond count as a duration.
///
/// # Errors
///
/// The function errors when the value is zero.
fn millis(value: Option<usize>, key: &str) -> Result<Option<Duration>, ConvertError> {
    let Some(ms) = positive(value, key)? else {
        return Ok(None);
    };
    Ok(Some(Duration::from_millis(
        u64::try_from(ms).unwrap_or(u64::MAX),
    )))
}

/// A paper color, `#rrggbb` or `#rrggbbaa`.
///
/// # Errors
///
/// The function errors when the value is no hex color of either length.
fn color(text: &str) -> Result<Color, ConvertError> {
    let hex = text.strip_prefix('#').unwrap_or(text);
    let bad = || ConvertError::Config("`background` must be `#rrggbb` or `#rrggbbaa`".into());
    // The ASCII test comes first, so every slice below sits on a character
    // boundary and a mistyped multi-byte color never panics.
    if !hex.is_ascii() || !matches!(hex.len(), 6 | 8) {
        return Err(bad());
    }
    let channel = |at: usize| u8::from_str_radix(&hex[at..at + 2], 16).map_err(|_| bad());
    let (r, g, b) = (channel(0)?, channel(2)?, channel(4)?);
    let a = if hex.len() == 8 { channel(6)? } else { 255 };
    Ok(Color::new(r, g, b, a))
}

/// The converter table of this process.
///
/// A broken config reports one error and leaves the built-in rules, so a typo
/// runs no program of the user and every other file keeps its own decoder.
static CONVERTERS: LazyLock<Converters> = LazyLock::new(|| match Converters::load() {
    Ok(table) => table,
    Err(err) => {
        tracing::error!(err = %err, "converter table");
        Converters::builtin()
    }
});

/// The rule table of this process.
///
/// The grid directory filter and a surface open read one table, so a
/// configured format lists exactly where it opens.
#[must_use]
pub fn rules() -> &'static Converters {
    &CONVERTERS
}

/// Whether a converter of this process claims `path`.
#[must_use]
pub fn claims(path: &Path) -> bool {
    rules().claims(path)
}

/// Convert `path` through the table of this process and open the answer.
///
/// # Errors
///
/// The function errors when no rule claims the file, or when the conversion
/// fails (see [`Converters::open`]).
pub fn open(path: &Path) -> Result<Box<dyn Surface>, SurfaceError> {
    CONVERTERS.open(path)
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use tempfile::TempDir;

    use super::*;
    use crate::surface::View;

    /// A red rectangle on a transparent page.
    const SVG: &str = r##"<svg xmlns="http://www.w3.org/2000/svg" width="100" height="50"><rect width="100" height="50" fill="#ff0000"/></svg>"##;

    /// A small red square in the top-left corner of a transparent page.
    const PATCH: &str = r##"<svg xmlns="http://www.w3.org/2000/svg" width="100" height="50"><rect width="10" height="10" fill="#ff0000"/></svg>"##;

    fn script(dir: &TempDir, name: &str, body: &str) -> PathBuf {
        use std::os::unix::fs::PermissionsExt as _;
        let path = dir.path().join(name);
        std::fs::write(&path, format!("#!/bin/sh\n{body}\n")).expect("write the script");
        let mut perms = std::fs::metadata(&path).expect("stat").permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&path, perms).expect("chmod the script");
        path
    }

    /// A rule that runs `program` with the default limits.
    fn rule(program: &Path) -> Rule {
        Rule {
            extensions: vec!["mmd".into()],
            command: vec![program.display().to_string()],
            timeout: DEFAULT_TIMEOUT,
            max_output: DEFAULT_OUTPUT,
            background: None,
        }
    }

    /// Merge config files in the order they are written.
    fn merged(texts: &[&str]) -> Converters {
        let parts = texts
            .iter()
            .map(|text| parse_file(text).expect("a valid config"));
        Converters::from_parts(parts)
    }

    #[test]
    fn lookup_reads_user_then_xdg_config_dirs() {
        let paths = lookup_paths(
            None,
            Some(OsStr::new("/home/u/.config")),
            Some(OsStr::new("/home/u")),
            Some(OsStr::new("/etc/vv:relative:/opt/config")),
        );
        assert_eq!(
            paths,
            vec![
                PathBuf::from("/home/u/.config/vv/converters.toml"),
                PathBuf::from("/etc/vv/vv/converters.toml"),
                PathBuf::from("/opt/config/vv/converters.toml"),
            ]
        );
    }

    #[test]
    fn lookup_falls_back_to_home_and_etc_xdg() {
        let paths = lookup_paths(None, None, Some(OsStr::new("/home/u")), None);
        assert_eq!(
            paths,
            vec![
                PathBuf::from("/home/u/.config/vv/converters.toml"),
                PathBuf::from("/etc/xdg/vv/converters.toml"),
            ]
        );
    }

    #[test]
    fn a_relative_xdg_config_home_falls_back_to_home() {
        let paths = lookup_paths(
            None,
            Some(OsStr::new("relative")),
            Some(OsStr::new("/home/u")),
            None,
        );
        assert_eq!(
            paths,
            vec![
                PathBuf::from("/home/u/.config/vv/converters.toml"),
                PathBuf::from("/etc/xdg/vv/converters.toml"),
            ]
        );
    }

    #[test]
    fn an_override_path_skips_the_user_and_system_files() {
        let paths = lookup_paths(
            Some(OsStr::new("/tmp/only.toml")),
            Some(OsStr::new("/home/u/.config")),
            Some(OsStr::new("/home/u")),
            Some(OsStr::new("/opt/config")),
        );
        assert_eq!(paths, vec![PathBuf::from("/tmp/only.toml")]);
    }

    #[test]
    fn a_higher_config_wins_one_extension_and_a_lower_rule_keeps_another() {
        let table = merged(&[
            "[[convert]]\next = [\"mmd\"]\ncommand = [\"user\"]\n",
            "[[convert]]\next = [\"mmd\", \"exr\"]\ncommand = [\"system\"]\n",
        ]);
        let mmd = table.rule(Path::new("a.mmd")).expect("the mmd rule");
        assert_eq!(mmd.program_name(), "user");
        let exr = table.rule(Path::new("a.exr")).expect("the exr rule");
        assert_eq!(exr.program_name(), "system");
    }

    #[test]
    fn each_config_file_applies_its_own_defaults() {
        let table = merged(&[
            "[defaults]\nslots = 1\ntimeout_ms = 100\n\n[[convert]]\next = [\"mmd\"]\ncommand = \
             [\"user\"]\n",
            "[defaults]\nslots = 3\ntimeout_ms = 200\nmax_output = 2048\n\n[[convert]]\next = \
             [\"exr\"]\ncommand = [\"system\"]\n",
        ]);
        let mmd = table.rule(Path::new("a.mmd")).expect("the mmd rule");
        assert_eq!(mmd.timeout, Duration::from_millis(100));
        assert_eq!(mmd.max_output, DEFAULT_OUTPUT);
        let exr = table.rule(Path::new("a.exr")).expect("the exr rule");
        assert_eq!(exr.timeout, Duration::from_millis(200));
        assert_eq!(exr.max_output, 2048);
        assert_eq!(table.slots.lock().to_string(), "1");
    }

    #[test]
    fn slots_come_from_the_first_file_that_sets_them() {
        let table = merged(&[
            "[[convert]]\next = [\"mmd\"]\ncommand = [\"user\"]\n",
            "[defaults]\nslots = 3\n\n[[convert]]\next = [\"exr\"]\ncommand = [\"system\"]\n",
        ]);
        assert_eq!(table.slots.lock().to_string(), "3");
    }

    #[test]
    fn load_paths_skips_missing_files_and_merges_the_present_ones() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let user = dir.path().join("user.toml");
        let system = dir.path().join("system.toml");
        std::fs::write(
            &user,
            "[[convert]]\next = [\"mmd\"]\ncommand = [\"user\"]\n",
        )
        .expect("write the user config");
        std::fs::write(
            &system,
            "[[convert]]\next = [\"exr\"]\ncommand = [\"system\"]\n",
        )
        .expect("write the system config");
        let table = Converters::load_paths(&[dir.path().join("missing.toml"), user, system])
            .expect("the present files load")
            .with_cache_dir(dir.path());
        assert_eq!(
            table
                .rule(Path::new("a.mmd"))
                .expect("the user rule")
                .program_name(),
            "user"
        );
        assert_eq!(
            table
                .rule(Path::new("a.exr"))
                .expect("the system rule")
                .program_name(),
            "system"
        );
    }

    #[test]
    fn a_table_of_the_built_in_rules_alone() {
        let table = Converters::builtin();
        assert!(!table.claims(Path::new("a/flow.mmd")));
        assert!(!table.claims(Path::new("FLOW.MMD")));
        assert!(!table.claims(Path::new("flow.mermaid")));
        assert!(!table.claims(Path::new("notes.txt")));
        assert!(!table.claims(Path::new("noext")));
        assert!(table.claims(Path::new("graph.dot")));
        assert!(table.claims(Path::new("graph.gv")));
    }

    #[test]
    fn a_rule_of_the_user_claims_an_extension_ahead_of_the_built_in_one() {
        let table =
            Converters::parse("[[convert]]\next = [\"dot\"]\ncommand = [\"graphviz-dot\"]\n")
                .expect("a valid table");
        let dot = table
            .rule(Path::new("graph.dot"))
            .expect("a rule claims it");
        assert_eq!(dot.program_name(), "graphviz-dot");
        // The built-in rule still claims the suffix the user left alone.
        let gv = table.rule(Path::new("graph.gv")).expect("a rule claims it");
        assert_eq!(gv.program_name(), crate::dot::rules()[0].program_name());
    }

    #[test]
    fn parse_reads_the_defaults_and_the_rules() {
        let table = Converters::parse(
            "[defaults]\nslots = 1\ntimeout_ms = 250\nmax_output = 4096\n\n[[convert]]\next = \
             [\".exr\"]\ncommand = [\"exr2svg\", \"-\"]\nbackground = \"#102030\"\n",
        )
        .expect("a valid table");
        assert!(table.claims(Path::new("photo.EXR")));
        assert!(!table.claims(Path::new("flow.mmd")));
        assert!(!table.claims(Path::new("photo.png")));
        let exr = table.rule(Path::new("photo.exr")).expect("the exr rule");
        assert_eq!(exr.command, vec!["exr2svg".to_owned(), "-".to_owned()]);
        assert_eq!(exr.background, Some(Color::new(0x10, 0x20, 0x30, 0xff)));
        assert_eq!(exr.timeout, Duration::from_millis(250));
        assert_eq!(exr.max_output, 4096);
        assert_eq!(table.slots.lock().to_string(), "1");
    }

    #[test]
    fn a_bad_paper_color_is_an_error_not_a_panic() {
        // Six bytes, but the second one is two bytes wide, so a slice at 2
        // would land inside a character.
        assert!(
            Converters::parse(
                "[[convert]]\next = [\"exr\"]\ncommand = [\"x\"]\nbackground = \"aébcd\"\n"
            )
            .is_err()
        );
    }

    #[test]
    fn an_empty_extension_is_an_error() {
        assert!(Converters::parse("[[convert]]\next = [\"\"]\ncommand = [\"x\"]\n").is_err());
    }

    #[test]
    fn the_documented_table_parses() {
        // The table of the module docstring, verbatim.
        let text = "\
[defaults]
slots = 2
timeout_ms = 15000
max_output = 67108864

[[convert]]
ext = [\"mmd\", \"mermaid\"]
command = [\"merman-cli\", \"render\", \"-\"]
background = \"#ffffff\"

[[convert]]
ext = [\"typ\"]
command = [\"typst\", \"compile\", \"--format\", \"pdf\", \"-\", \"/dev/stdout\"]
timeout_ms = 30000
";
        let table = Converters::parse(text).expect("the documented table parses");
        assert!(table.claims(Path::new("flow.mermaid")));
        let rule = table.rule(Path::new("flow.mmd")).expect("the mmd rule");
        assert_eq!(rule.background, Some(Color::WHITE));
        assert_eq!(
            rule.command,
            vec!["merman-cli".to_owned(), "render".into(), "-".into()]
        );
        assert_eq!(rule.timeout, DEFAULT_TIMEOUT);
        let typst = table.rule(Path::new("doc.typ")).expect("the typ rule");
        assert_eq!(typst.timeout, Duration::from_secs(30));
        assert_eq!(typst.background, None, "a page paints its own paper");
        assert_eq!(table.slots.lock().to_string(), "2");
    }

    #[test]
    fn a_rule_without_paper_leaves_the_page_transparent() {
        let table = Converters::parse(
            "[[convert]]\next = [\"mmd\"]\ncommand = [\"merman-cli\", \"render\", \"-\"]\n",
        )
        .expect("a valid table");
        let mmd = table.rule(Path::new("flow.mmd")).expect("the mmd rule");
        assert_eq!(mmd.background, None, "the rule states no paper");
    }

    #[test]
    fn parse_rejects_a_zero_count() {
        assert!(Converters::parse("[defaults]\nslots = 0\n").is_err());
        assert!(Converters::parse("[defaults]\ntimeout_ms = 0\n").is_err());
        assert!(
            Converters::parse("[[convert]]\next = [\"exr\"]\ncommand = [\"x\"]\nmax_output = 0\n")
                .is_err()
        );
        assert!(Converters::parse("[defaults]\nmax_output = -1\n").is_err());
    }

    #[test]
    fn parse_rejects_an_unknown_key_in_a_rule() {
        assert!(
            Converters::parse(
                "[[convert]]\next = [\"exr\"]\ncommand = [\"x\"]\ncolour = \"red\"\n"
            )
            .is_err()
        );
        assert!(Converters::parse("[defaults]\nslot = 1\n").is_err());
    }

    #[test]
    fn parse_rejects_a_bad_table() {
        assert!(Converters::parse("[wat]\nx = 1\n").is_err());
        assert!(Converters::parse("[[convert]]\next = [\"exr\"]\n").is_err());
        assert!(Converters::parse("[[convert]]\ncommand = [\"x\"]\n").is_err());
        assert!(
            Converters::parse(
                "[[convert]]\next = [\"exr\"]\ncommand = [\"x\"]\nbackground = \"white\"\n"
            )
            .is_err()
        );
    }

    #[test]
    fn a_converter_opens_an_svg_surface() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let program = script(
            &dir,
            "cat.sh",
            &format!("cat > /dev/null\nprintf '%s' '{SVG}'"),
        );
        let table = Converters::in_dir(vec![rule(&program)], dir.path());
        let path = dir.path().join("flow.mmd");
        std::fs::write(&path, "flowchart LR\n").expect("write the source");
        let surface = table.open(&path).expect("the converted surface");
        assert_eq!(surface.plane_count(), 1);
        let base = surface
            .render(View::whole(0, 1.0))
            .expect("the base raster");
        assert_eq!(base.width(), crate::dim::ImgW::new(1024));
        assert_eq!(base.height(), crate::dim::ImgH::new(512));
        assert_eq!(&base.as_rgba()[..4], &[255, 0, 0, 255]);
    }

    #[test]
    fn a_rule_paints_its_own_paper() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let program = script(
            &dir,
            "patch.sh",
            &format!("cat > /dev/null\nprintf '%s' '{PATCH}'"),
        );
        let mut rule = rule(&program);
        rule.background = Some(Color::WHITE);
        let table = Converters::in_dir(vec![rule], dir.path());
        let path = dir.path().join("flow.mmd");
        std::fs::write(&path, "x").expect("write the source");
        let base = table
            .open(&path)
            .expect("the converted surface")
            .render(View::whole(0, 1.0))
            .expect("the base raster");
        // The page is transparent below and right of the red square, which the
        // rule's paper fills opaque.
        let last = base.as_rgba().len() - 4;
        assert_eq!(&base.as_rgba()[last..], &[255, 255, 255, 255]);
    }

    #[test]
    fn a_converter_opens_a_pdf_answer_as_a_document() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let pdf = dir.path().join("answer.pdf");
        std::fs::write(&pdf, crate::pdf::TWO_PAGE_PDF).expect("write the PDF");
        let program = script(
            &dir,
            "doc.sh",
            &format!("cat > /dev/null\ncat '{}'", pdf.display()),
        );
        let table = Converters::in_dir(vec![rule(&program)], dir.path());
        let path = dir.path().join("doc.mmd");
        std::fs::write(&path, "a source the viewer does not parse").expect("write the source");
        let surface = table.open(&path).expect("the converted document");
        assert_eq!(surface.plane_count(), 2);
        assert_eq!(
            surface.bounds(1).expect("the second page"),
            crate::surface::Size { w: 200.0, h: 100.0 }
        );
        assert!(surface.previews());
        assert!(surface.can_refine());
    }

    #[test]
    fn a_pdf_answer_becomes_a_book_over_the_source() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let pdf = dir.path().join("answer.pdf");
        std::fs::write(&pdf, crate::pdf::TWO_PAGE_PDF).expect("write the PDF");
        let program = script(
            &dir,
            "book.sh",
            &format!("cat > /dev/null\ncat '{}'", pdf.display()),
        );
        let table = Converters::in_dir(vec![rule(&program)], dir.path());
        let path = dir.path().join("doc.mmd");
        std::fs::write(&path, "x").expect("write the source");
        let plain = table.open(&path).expect("the converted document");
        assert_eq!(plain.plane_count(), 2);
        let inner: std::sync::Arc<dyn Surface> = plain.into();
        let book = crate::book::BookSurface::new(inner).expect("the book");
        assert_eq!(book.plane_count(), 1, "a book is one plane");
    }

    #[test]
    fn a_rule_runs_in_the_directory_of_the_source() {
        let dir = tempfile::tempdir().expect("a temp dir");
        // The converter answers a relative path, so the answer arrives only
        // when the working directory holds it.
        std::fs::write(
            dir.path().join("part.svg"),
            "<svg xmlns='http://www.w3.org/2000/svg' width='10' height='10'><rect width='10' \
             height='10' fill='#ff0000'/></svg>",
        )
        .expect("write the relative part");
        let program = script(&dir, "rel.sh", "cat > /dev/null\ncat part.svg");
        let table = Converters::in_dir(vec![rule(&program)], dir.path());
        let path = dir.path().join("doc.mmd");
        std::fs::write(&path, "x").expect("write the source");
        let surface = table.open(&path).expect("the answer beside the source");
        assert_eq!(surface.plane_count(), 1);
    }

    #[test]
    fn a_bare_file_name_runs_in_the_current_directory() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let program = script(&dir, "quiet.sh", "exit 0");
        // The parent of a bare file name is the empty path, which names no
        // directory, so a spawn that took it as the working one would fail on
        // the invocation every user types first.
        assert_eq!(Path::new("graph.mmd").parent(), Some(Path::new("")));
        let mut child = spawn(&rule(&program), Path::new("graph.mmd").parent())
            .expect("the program starts in the current directory");
        child.wait().expect("the program ends");
    }

    #[test]
    fn a_failing_converter_reports_its_code_and_stderr() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let program = script(&dir, "fail.sh", "echo 'no diagram here' >&2\nexit 3");
        let table = Converters::in_dir(vec![rule(&program)], dir.path());
        let path = dir.path().join("flow.mmd");
        std::fs::write(&path, "x").expect("write the source");
        let Err(err) = table.open(&path) else {
            panic!("the conversion fails");
        };
        let text = err.to_string();
        assert!(text.contains("code 3"), "{text}");
        assert!(text.contains("no diagram here"), "{text}");
    }

    #[test]
    fn a_slow_converter_is_killed() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let program = script(&dir, "slow.sh", "cat > /dev/null\nsleep 30");
        let mut rule = rule(&program);
        rule.timeout = Duration::from_millis(100);
        let table = Converters::in_dir(vec![rule], dir.path());
        let path = dir.path().join("flow.mmd");
        std::fs::write(&path, "x").expect("write the source");
        let started = Instant::now();
        let Err(err) = table.open(&path) else {
            panic!("the conversion times out");
        };
        assert!(err.to_string().contains("ran longer"), "{err}");
        assert!(started.elapsed() < Duration::from_secs(5), "the kill lands");
    }

    #[test]
    fn a_flood_of_output_hits_the_cap() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let program = script(&dir, "flood.sh", "cat > /dev/null\nyes '<svg/>'");
        let mut rule = rule(&program);
        rule.max_output = 1024;
        let table = Converters::in_dir(vec![rule], dir.path());
        let path = dir.path().join("flow.mmd");
        std::fs::write(&path, "x").expect("write the source");
        let Err(err) = table.open(&path) else {
            panic!("the cap stops the read");
        };
        assert!(err.to_string().contains("output cap"), "{err}");
    }

    #[test]
    fn a_source_past_the_cap_is_refused() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let program = script(
            &dir,
            "cat.sh",
            &format!("cat > /dev/null\nprintf '%s' '{SVG}'"),
        );
        let table = Converters::in_dir(vec![rule(&program)], dir.path());
        let path = dir.path().join("flow.mmd");
        std::fs::write(&path, vec![b'x'; MAX_SOURCE + 1]).expect("write the source");
        let Err(err) = table.open(&path) else {
            panic!("the cap refuses the source");
        };
        assert!(err.to_string().contains("source cap"), "{err}");
    }

    #[test]
    fn an_answer_that_is_no_svg_fails_readably() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let program = script(&dir, "html.sh", "cat > /dev/null\necho '<html></html>'");
        let table = Converters::in_dir(vec![rule(&program)], dir.path());
        let path = dir.path().join("flow.mmd");
        std::fs::write(&path, "x").expect("write the source");
        let Err(err) = table.open(&path) else {
            panic!("html is no svg");
        };
        assert!(
            err.to_string()
                .contains("neither a PDF nor an SVG document"),
            "{err}"
        );
    }

    #[test]
    fn a_second_open_reads_the_cached_svg() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let program = script(
            &dir,
            "cache.sh",
            &format!("cat > /dev/null\nprintf '%s' '{SVG}'"),
        );
        let table = Converters::in_dir(vec![rule(&program)], dir.path());
        let path = dir.path().join("flow.mmd");
        std::fs::write(&path, "flowchart LR\n").expect("write the source");
        table.open(&path).expect("the first conversion");
        // The program is gone, so only the cache can answer now.
        std::fs::remove_file(&program).expect("remove the script");
        table.open(&path).expect("the cached conversion");
    }

    #[test]
    fn a_chatty_stderr_keeps_the_answer() {
        let dir = tempfile::tempdir().expect("a temp dir");
        // 2000 lines, far past the 4 KiB the error message keeps.
        let body = format!(
            r#"cat > /dev/null
i=0
while [ $i -lt 2000 ]; do
  echo "a warning line $i" >&2
  i=$((i+1))
done
printf '%s' '{SVG}'
"#
        );
        let program = script(&dir, "noisy.sh", &body);
        let table = Converters::in_dir(vec![rule(&program)], dir.path());
        let path = dir.path().join("flow.mmd");
        std::fs::write(&path, "x").expect("write the source");
        // A closed stderr would kill the child with `SIGPIPE` before it writes
        // its answer, so the surface must open.
        table
            .open(&path)
            .expect("the chatty converter still answers");
    }

    #[test]
    fn a_grandchild_that_holds_stdout_keeps_the_answer() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let program = script(
            &dir,
            "fork.sh",
            &format!("cat > /dev/null\n(sleep 30) &\nprintf '%s' '{SVG}'"),
        );
        let table = Converters::in_dir(vec![rule(&program)], dir.path());
        let path = dir.path().join("flow.mmd");
        std::fs::write(&path, "x").expect("write the source");
        // The pipe never reaches its end, so the worker takes what arrived
        // once the grace period runs out: one period for both pipes, never
        // one apiece.
        let started = Instant::now();
        let base = table
            .open(&path)
            .expect("the answer survives the open pipe")
            .render(View::whole(0, 1.0))
            .expect("the base raster");
        assert_eq!(&base.as_rgba()[..4], &[255, 0, 0, 255]);
        assert!(
            started.elapsed() < GRACE + Duration::from_millis(1500),
            "one grace period covers the two pipes, took {:?}",
            started.elapsed()
        );
    }

    #[test]
    fn a_timed_out_converter_takes_its_helpers_with_it() {
        let dir = tempfile::tempdir().expect("a temp dir");
        // The helper writes its own pid, so the test can follow it after the
        // clock kills the converter that started it.
        let pidfile = dir.path().join("helper.pid");
        let program = script(
            &dir,
            "fork.sh",
            &format!(
                "cat > /dev/null\nsleep 30 &\necho $! > '{}'\nsleep 30",
                pidfile.display()
            ),
        );
        let mut rule = rule(&program);
        rule.timeout = Duration::from_millis(500);
        let table = Converters::in_dir(vec![rule], dir.path());
        let path = dir.path().join("flow.mmd");
        std::fs::write(&path, "x").expect("write the source");
        let Err(err) = table.open(&path) else {
            panic!("the conversion times out");
        };
        assert!(err.to_string().contains("ran longer"), "{err}");
        let pid = std::fs::read_to_string(&pidfile)
            .expect("the helper wrote its pid")
            .trim()
            .to_owned();
        // The clock kills the group the spawn created, so the helper leaves
        // with the converter instead of holding a browser open.
        let alive = || Path::new(&format!("/proc/{pid}")).exists();
        let deadline = Instant::now() + Duration::from_secs(5);
        while alive() && Instant::now() < deadline {
            std::thread::sleep(POLL);
        }
        assert!(!alive(), "the helper of the timed-out converter died");
    }

    #[test]
    fn one_slot_serializes_the_conversions() {
        use std::sync::mpsc;
        let slots = Arc::new(Slots::new(1));
        let held = slots.acquire();
        let (tx, rx) = mpsc::channel();
        let worker = {
            let slots = Arc::clone(&slots);
            std::thread::spawn(move || {
                let _second = slots.acquire();
                let _ = tx.send(());
            })
        };
        // The second worker waits while the one slot stays held.
        assert!(
            rx.recv_timeout(Duration::from_millis(50)).is_err(),
            "the second conversion must wait"
        );
        drop(held);
        rx.recv_timeout(Duration::from_secs(5))
            .expect("the released slot lets the second conversion start");
        worker.join().expect("the worker ends");
    }
}
