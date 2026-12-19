//! The deep display pass: one owner for the build, the encode queue and the
//! fallback of a display list.
//!
//! The pass builds its `vello` renderer lazily when the first list arrives, on a
//! worker when the host can spare a thread and on the frame thread otherwise.
//! The same pure state machine drives both adapters, so a stale encode and a
//! lost worker follow one set of rules.

use std::{
    sync::{
        Arc,
        mpsc::{self, Receiver, Sender},
    },
    thread,
    time::Instant,
};

use vv_core::wake::Wake;

use super::scene::{
    Ask, Decision, Encoder, InlineEncode, Painted, Prepared, Request, SceneError, SceneView,
};
use crate::{
    draw::Color,
    render::Renderer,
    scene::Primitive,
    texture::{Filter, Uploader},
};

/// The milliseconds between `start` and now, the value every timing event of the
/// pass carries under the field `ms`.
fn ms_since(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

/// The result of the encode answer a worker sent.
trait AnswersAsk {
    fn answers(&self, ask: &Ask) -> bool;
}

impl AnswersAsk for Prepared {
    fn answers(&self, ask: &Ask) -> bool {
        Prepared::answers(self, ask)
    }
}

/// What a frame that needs an encode asks the coordinator to do.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FrameNeed {
    /// No encode is in flight, so the ask can go to the worker.
    Schedule,
    /// An encode is already in flight or no worker can take one.
    Wait,
}

/// The pure coordination state of one display pass.
///
/// It owns no wgpu handle and no vello scene, so tests drive it with synthetic
/// build results, asks and answers without a GPU or a thread.
struct PassState<V> {
    built: Option<V>,
    building: bool,
    worker: bool,
    pending: Option<Ask>,
    failed: bool,
}

impl<V> PassState<V> {
    fn new() -> Self {
        Self {
            built: None,
            building: false,
            worker: false,
            pending: None,
            failed: false,
        }
    }

    fn failed(&self) -> bool {
        self.failed
    }

    fn view(&self) -> Option<&V> {
        self.built.as_ref()
    }

    fn view_mut(&mut self) -> Option<&mut V> {
        self.built.as_mut()
    }

    fn has_pending(&self) -> bool {
        self.pending.is_some()
    }

    fn is_worker(&self) -> bool {
        self.worker && !self.failed
    }

    fn is_building(&self) -> bool {
        self.building
    }

    fn needs_build(&self) -> bool {
        !self.failed && !self.building && self.built.is_none()
    }

    fn start_build(&mut self, worker: bool) {
        self.building = true;
        self.worker = worker;
    }

    fn on_build_ok(&mut self, view: V) {
        self.built = Some(view);
        self.building = false;
    }

    fn on_build_err(&mut self) {
        self.failed = true;
        self.building = false;
        self.worker = false;
    }

    fn on_worker_gone(&mut self) {
        self.building = false;
        self.pending = None;
        self.failed = true;
        self.worker = false;
    }

    fn can_schedule(&self) -> bool {
        !self.failed && self.worker && self.pending.is_none()
    }

    fn on_scheduled(&mut self, ask: Ask) {
        self.pending = Some(ask);
    }

    fn on_ahead_scheduled(&mut self, ask: Ask) {
        self.pending = Some(ask);
    }

    fn frame_need(&self) -> FrameNeed {
        if self.can_schedule() {
            FrameNeed::Schedule
        } else {
            FrameNeed::Wait
        }
    }

    fn accept_answer<P: AnswersAsk>(&mut self, prepared: P) -> Option<P> {
        let asked = self.pending.take()?;
        prepared.answers(&asked).then_some(prepared)
    }

    fn ahead_allowed(&self, decision: &Decision) -> bool {
        self.is_worker() && !self.has_pending() && matches!(decision, Decision::Fresh)
    }
}

/// The two ends of the worker that builds the pass and encodes its lists.
struct Worker {
    /// The frames to encode, in the order the pass asked for them.
    asks: Sender<Ask>,
    /// The encodes it finished, one per ask.
    answers: Receiver<Prepared>,
}

/// One display-list pass: the `vello` target, the worker that encodes its lists,
/// the fallback when a frame cannot be encoded, and the pure state machine both
/// the worker and the in-place adapter obey.
///
/// The pass builds lazily when the first list arrives. A host that can spare a
/// thread gets a worker for the build and every encode after it; a host that
/// cannot encodes in place. The caller keeps no encode or worker-loss rule of its
/// own: it calls [`Self::draw`] once per frame and paints the raster behind the
/// list when the call answers `false`.
pub struct DisplayPass {
    state: PassState<SceneView>,
    worker: Option<Worker>,
    building: Option<Receiver<Result<SceneView, SceneError>>>,
    wake: Wake,
}

impl Default for DisplayPass {
    fn default() -> Self {
        Self::with_wake(Wake::default())
    }
}

impl DisplayPass {
    /// Build a pass whose workers wake the host through `wake`.
    #[must_use]
    pub fn with_wake(wake: Wake) -> Self {
        Self {
            state: PassState::new(),
            worker: None,
            building: None,
            wake,
        }
    }

    /// Forget the picture on screen, because the view took another picture over.
    ///
    /// The pass keeps painting the encode it holds while a worker writes the next
    /// one, which for two files of one page size is the file before it again.
    pub fn forget(&mut self) {
        if let Some(view) = self.state.view_mut() {
            view.forget();
        }
    }

    /// Draw `list` over the window, and answer whether it painted.
    ///
    /// The list is written in surface units and `request.frame` maps them onto
    /// the window, so the primitives render at the zoom and the turn the window
    /// shows. `true` answers a frame the list painted, including the paint on
    /// screen placed where this frame puts the same surface units; `false`
    /// answers a frame with no pass yet and a frame whose encode is still being
    /// written with no picture behind it, so the caller paints its raster
    /// fallback.
    pub fn draw(
        &mut self,
        r: &mut Renderer,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        list: &Arc<[Primitive]>,
        request: Request<'_>,
    ) -> bool {
        if self.state.failed() {
            return false;
        }
        self.poll(device, r);
        if self.state.failed() || self.state.view().is_none() {
            return false;
        }
        if !self.state.is_worker() {
            return self.draw_inline(r, device, queue, list, request);
        }
        let Some(view) = self.state.view_mut() else {
            return false;
        };
        let decision = view.frame(device, queue, list, request);
        if let Decision::Needs(ask) = decision.clone() {
            match self.state.frame_need() {
                FrameNeed::Schedule => {
                    let sent = self
                        .worker
                        .as_ref()
                        .map(|worker| worker.asks.send(ask.clone()));
                    match sent {
                        Some(Ok(())) => self.state.on_scheduled(ask),
                        Some(Err(err)) => {
                            tracing::warn!(err = %err, "display list worker gone");
                            self.state.on_worker_gone();
                            self.worker = None;
                        }
                        None => {}
                    }
                }
                FrameNeed::Wait => {}
            }
        }
        tracing::trace!(
            bits = list.len(),
            decision = ?decision,
            pan_y = request.frame.pan.y,
            scale_y = request.frame.scale.y,
            "draw list"
        );
        let listed = self.state.view().is_some_and(|view| {
            view.painted(&decision, request.frame)
                .is_some_and(|painted| composite(r, painted, request.picture))
        });
        if self.state.ahead_allowed(&decision)
            && let Some(view) = self.state.view()
        {
            let ahead = request
                .ahead
                .iter()
                .flatten()
                .find_map(|frame| view.ahead(list, frame, request.size, request.list_box));
            if let Some(ask) = ahead {
                let sent = self
                    .worker
                    .as_ref()
                    .map(|worker| worker.asks.send(ask.clone()));
                match sent {
                    Some(Ok(())) => self.state.on_ahead_scheduled(ask),
                    Some(Err(err)) => {
                        tracing::warn!(err = %err, "display list worker gone");
                        self.state.on_worker_gone();
                        self.worker = None;
                    }
                    None => {}
                }
            }
        }
        listed
    }

    /// Poll the build and the encode answer a worker finished, and ask for the
    /// pass when there is none.
    fn poll(&mut self, device: &wgpu::Device, r: &Renderer) {
        if self.state.failed() {
            return;
        }
        if self.state.is_building() {
            let received = self.building.as_ref().map(Receiver::try_recv);
            match received {
                Some(Ok(Ok(built))) => {
                    self.building = None;
                    self.state.on_build_ok(built);
                }
                Some(Ok(Err(_))) => {
                    self.building = None;
                    self.state.on_build_err();
                    self.worker = None;
                }
                Some(Err(mpsc::TryRecvError::Empty)) => {}
                Some(Err(mpsc::TryRecvError::Disconnected)) => {
                    tracing::warn!("display list worker gone");
                    self.building = None;
                    self.state.on_worker_gone();
                    self.worker = None;
                }
                None => {
                    tracing::warn!("display list worker gone");
                    self.state.on_worker_gone();
                    self.worker = None;
                }
            }
        }
        if self.state.needs_build() {
            let (building, worker) = ask_for_pass(device, r.uploader(), &self.wake);
            let has_worker = worker.is_some();
            self.building = Some(building);
            self.worker = worker;
            self.state.start_build(has_worker);
        }
        self.settle_encode();
    }

    /// Install the encode the worker finished, and let the next frame ask again.
    fn settle_encode(&mut self) {
        if !self.state.is_worker() || !self.state.has_pending() {
            return;
        }
        let received = self.worker.as_ref().map(|worker| worker.answers.try_recv());
        match received {
            Some(Ok(prepared)) => {
                if let Some(prepared) = self.state.accept_answer(prepared)
                    && let Some(view) = self.state.view_mut()
                {
                    view.install(prepared);
                }
            }
            Some(Err(mpsc::TryRecvError::Empty)) | None => {}
            Some(Err(mpsc::TryRecvError::Disconnected)) => {
                tracing::warn!("display list worker gone");
                self.state.on_worker_gone();
                self.worker = None;
            }
        }
    }

    /// Draw through the in-place adapter, sharing the same encode rules as the
    /// worker path.
    fn draw_inline(
        &mut self,
        r: &mut Renderer,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        list: &Arc<[Primitive]>,
        request: Request<'_>,
    ) -> bool {
        let mut encodes = 0;
        loop {
            let decided = self
                .state
                .view_mut()
                .expect("a built display pass")
                .frame(device, queue, list, request);
            let decision = match decided {
                Decision::Needs(ask) => {
                    let encoded = self
                        .state
                        .view_mut()
                        .expect("a built display pass")
                        .encode_inline(ask.clone());
                    match encoded {
                        InlineEncode::NoEncoder => {
                            return self
                                .state
                                .view()
                                .expect("a built display pass")
                                .painted(&Decision::Needs(ask), request.frame)
                                .is_some_and(|painted| composite(r, painted, request.picture));
                        }
                        InlineEncode::Prepared(prepared) => {
                            self.state
                                .view_mut()
                                .expect("a built display pass")
                                .install(prepared);
                            encodes += 1;
                            if encodes > 2 {
                                tracing::warn!("display list encode did not land");
                                return self
                                    .state
                                    .view()
                                    .expect("a built display pass")
                                    .painted(&Decision::Nothing, request.frame)
                                    .is_some_and(|painted| composite(r, painted, request.picture));
                            }
                            continue;
                        }
                    }
                }
                decision @ (Decision::Fresh | Decision::Stale | Decision::Nothing) => decision,
            };
            return self
                .state
                .view()
                .expect("a built display pass")
                .painted(&decision, request.frame)
                .is_some_and(|painted| composite(r, painted, request.picture));
        }
    }
}

/// Composite one paint of the pass over the window.
///
/// The draw takes the placement the pass answers instead of the whole window, so a
/// frame the pass reused lands where the window it was painted for puts the same
/// surface units (see [`SceneView::frame`]).
fn composite(r: &mut Renderer, painted: Painted<'_>, picture: bool) -> bool {
    if picture {
        r.texture(
            painted.texture,
            painted.src,
            painted.quad,
            Color::WHITE,
            Filter::Linear,
        );
    } else {
        r.texture_plain(
            painted.texture,
            painted.src,
            painted.quad,
            Color::WHITE,
            Filter::Linear,
        );
    }
    true
}

/// Ask a worker for a display-list pass, and for the encodes of the lists it draws
/// after it.
///
/// A device and an uploader are `Send + Sync` handles, so the worker builds the
/// pass against the same device the frames draw with.
/// `None` answers a host that could spare no thread: the pass is then built here
/// and keeps its encoder (see [`build_pass`]).
fn ask_for_pass(
    device: &wgpu::Device,
    uploader: Uploader,
    wake: &Wake,
) -> (Receiver<Result<SceneView, SceneError>>, Option<Worker>) {
    let (pass_tx, pass_rx) = mpsc::channel();
    let (ask_tx, ask_rx) = mpsc::channel();
    let (answer_tx, answer_rx) = mpsc::channel();
    // The two clones buy the worker its own handles, because the frame keeps the
    // ones it draws with either way.
    let (worker_device, worker_uploader) = (device.clone(), uploader.clone());
    let worker_pass_tx = pass_tx.clone();
    let worker_wake = wake.clone();
    let spawned = thread::Builder::new()
        .name("vv-scene".to_owned())
        .spawn(move || {
            serve_pass(
                &worker_device,
                worker_uploader,
                &worker_pass_tx,
                &ask_rx,
                &answer_tx,
                &worker_wake,
            );
        });
    if let Err(err) = spawned {
        tracing::warn!(err = %err, "display list worker");
        build_pass(device, uploader, &pass_tx);
        wake.wake();
        return (pass_rx, None);
    }
    (
        pass_rx,
        Some(Worker {
            asks: ask_tx,
            answers: answer_rx,
        }),
    )
}

/// Build one pass, hand it over, and encode the lists the frame loop asks for.
///
/// The encoder leaves the pass before the frame loop sees it, so the encode of every
/// list after the first runs on this thread and never on a frame's (see
/// [`serve_encodes`]).
fn serve_pass(
    device: &wgpu::Device,
    uploader: Uploader,
    pass_tx: &Sender<Result<SceneView, SceneError>>,
    asks: &Receiver<Ask>,
    answers: &Sender<Prepared>,
    wake: &Wake,
) {
    let started = Instant::now();
    let built = SceneView::new(device, uploader);
    let mut view = match built {
        Ok(view) => {
            tracing::debug!(ms = ms_since(started), "display list build");
            view
        }
        Err(err) => {
            tracing::warn!(err = %err, "display list build");
            // A dropped receiver means the run ended while the build ran, and
            // the failure goes with this answer.
            if pass_tx.send(Err(err)).is_ok() {
                wake.wake();
            }
            return;
        }
    };
    let Some(mut encoder) = view.take_encoder() else {
        return;
    };
    if pass_tx.send(Ok(view)).is_ok() {
        wake.wake();
    } else {
        return;
    }
    serve_encodes(&mut encoder, asks, answers, wake);
}

/// Encode every frame the pass asks for, until the frame loop drops its end.
fn serve_encodes(
    encoder: &mut Encoder,
    asks: &Receiver<Ask>,
    answers: &Sender<Prepared>,
    wake: &Wake,
) {
    while let Ok(ask) = asks.recv() {
        let started = Instant::now();
        let prepared = ask.prepare(encoder);
        tracing::debug!(ms = ms_since(started), "display list encode");
        if answers.send(prepared).is_ok() {
            wake.wake();
        } else {
            break;
        }
    }
}

/// Build one pass on the calling thread and hand it over with its encoder.
///
/// A host that could spare no thread takes this route, so every encode after it
/// costs the frame that asks (see [`DisplayPass::draw`]).
fn build_pass(
    device: &wgpu::Device,
    uploader: Uploader,
    tx: &Sender<Result<SceneView, SceneError>>,
) {
    let started = Instant::now();
    let built = SceneView::new(device, uploader);
    match &built {
        Ok(_) => tracing::debug!(ms = ms_since(started), "display list build"),
        Err(err) => tracing::warn!(err = %err, "display list build"),
    }
    // A dropped receiver means the run ended while the build ran, and the pass
    // goes with this answer.
    let _ = tx.send(built);
}

#[cfg(test)]
mod tests {
    use vello::kurbo::Rect;

    use super::*;

    struct FakeView;

    #[derive(Debug)]
    struct FakePrepared {
        answers: bool,
    }

    impl AnswersAsk for FakePrepared {
        fn answers(&self, _ask: &Ask) -> bool {
            self.answers
        }
    }

    fn ask(scale: f64) -> Ask {
        Ask {
            list: Arc::from(Vec::<Primitive>::new()),
            plane: (10.0, 10.0),
            band: Rect::new(0.0, 0.0, 10.0, 10.0),
            scale,
            list_box: None,
        }
    }

    fn built(worker: bool) -> PassState<FakeView> {
        let mut state = PassState::new();
        state.start_build(worker);
        state.on_build_ok(FakeView);
        state
    }

    #[test]
    fn a_build_failure_latches_the_raster_fallback() {
        let mut state: PassState<FakeView> = PassState::new();
        assert!(state.needs_build());
        state.start_build(true);
        assert!(state.is_building());
        state.on_build_err();
        assert!(state.failed());
        assert!(!state.building);
        assert!(!state.worker);
        assert!(!state.is_building());
        assert!(!state.is_worker());
        assert!(!state.needs_build());
        assert!(state.view().is_none());
    }

    #[test]
    fn a_worker_that_died_while_building_latches() {
        let mut state: PassState<FakeView> = PassState::new();
        state.start_build(true);
        state.on_worker_gone();
        assert!(state.failed());
        assert!(!state.building);
        assert!(!state.is_worker());
        assert!(!state.needs_build());
    }

    #[test]
    fn a_worker_that_died_while_encoding_latches() {
        let mut state = built(true);
        let ask = ask(1.0);
        assert_eq!(state.frame_need(), FrameNeed::Schedule);
        state.on_scheduled(ask);
        assert!(state.has_pending());
        state.on_worker_gone();
        assert!(state.failed());
        assert!(!state.is_worker());
        assert!(!state.has_pending());
    }

    #[test]
    fn a_pending_ask_waits_until_its_answer_lands() {
        let mut state = built(true);
        let ask = ask(1.0);
        assert_eq!(state.frame_need(), FrameNeed::Schedule);
        state.on_scheduled(ask);
        assert_eq!(state.frame_need(), FrameNeed::Wait);
        assert!(
            state
                .accept_answer(FakePrepared { answers: true })
                .is_some()
        );
        assert_eq!(state.frame_need(), FrameNeed::Schedule);
    }

    #[test]
    fn a_stale_prepared_answer_is_dropped() {
        let mut state = built(true);
        let ask = ask(1.0);
        state.on_scheduled(ask.clone());
        assert!(
            state
                .accept_answer(FakePrepared { answers: false })
                .is_none()
        );
        assert!(!state.has_pending());
        state.on_scheduled(ask);
        assert!(
            state
                .accept_answer(FakePrepared { answers: true })
                .is_some()
        );
        assert!(!state.has_pending());
    }

    #[test]
    fn ahead_is_scheduled_only_when_idle_on_fresh_frame() {
        let mut state = built(true);
        assert!(state.ahead_allowed(&Decision::Fresh));
        assert!(!state.ahead_allowed(&Decision::Stale));
        assert!(!state.ahead_allowed(&Decision::Nothing));
        let ask = ask(1.0);
        state.on_scheduled(ask);
        assert!(!state.ahead_allowed(&Decision::Fresh));
        assert!(
            state
                .accept_answer(FakePrepared { answers: true })
                .is_some()
        );
        assert!(state.ahead_allowed(&Decision::Fresh));

        let inline = built(false);
        assert!(!inline.ahead_allowed(&Decision::Fresh));
    }
}
