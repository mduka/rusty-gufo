//! TCP listener, tokio runtime, accept loop, connection limit enforcement,
//! periodic device-loss polling, and graceful shutdown.

use std::net::TcpListener as StdTcpListener;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use tokio::net::TcpListener;
use tokio::runtime::{Builder, Runtime};
use tokio::sync::watch;

use crate::connection::{
    ConnSlot, ConnectionContext, ConnectionOptions, ConnectionTracker, LivenessProbes,
    reject_overloaded, serve_connection, serve_liveness_probe,
};
use crate::platform::{bind_tcp_listener, is_addr_in_use, parse_listen_address};

pub(crate) struct DeviceLostCallback(pub(crate) Box<dyn Fn() -> bool + Send + Sync>);

impl DeviceLostCallback {
    fn check(&self) -> bool {
        (self.0)()
    }
}

/// The application's health answer, requested by the transport when the
/// connection budget is spent and no request slot exists to dispatch through.
/// The answer - status line, headers and body - is written into a buffer this
/// side owns, so the transport writes back exactly what the application
/// composed and frames nothing itself.
pub(crate) struct LivenessCallback(pub(crate) crate::GufoHttpLivenessFn);

impl LivenessCallback {
    /// The answer to write, or `None` when the application had none: it
    /// returned 0, or a length this side cannot trust because it exceeds the
    /// buffer handed in. `None` closes the connection unanswered rather than
    /// answering on the application's behalf.
    pub(crate) fn answer<'a>(&self, buf: &'a mut [u8]) -> Option<&'a [u8]> {
        let written = (self.0)(buf);
        // A callee that reported a longer answer than the buffer can hold
        // gets no answer at all.
        (written > 0 && written <= buf.len()).then(|| &buf[..written])
    }
}

pub struct GufoHttpServer {
    runtime: Runtime,
    listener: Mutex<Option<StdTcpListener>>,
    port: u16,
    options: Arc<ConnectionOptions>,
    device_lost: Option<Arc<DeviceLostCallback>>,
    liveness: Option<Arc<LivenessCallback>>,
    stopped: Arc<AtomicBool>,
    shutdown_tx: watch::Sender<bool>,
    tracker: Arc<ConnectionTracker>,
}

impl GufoHttpServer {
    pub(crate) fn start(
        host: &str,
        port: i32,
        options: ConnectionOptions,
        device_lost: Option<DeviceLostCallback>,
        liveness: Option<LivenessCallback>,
    ) -> Result<Self, String> {
        let port_u16 = u16::try_from(port).map_err(|_| {
            "host must be an IPv4 or IPv6 address and port must be between 0 and 65535".to_string()
        })?;
        let addr = parse_listen_address(host, port_u16).ok_or_else(|| {
            "host must be an IPv4 or IPv6 address and port must be between 0 and 65535".to_string()
        })?;
        let std_listener = bind_tcp_listener(addr, 128).map_err(|err| {
            let mut msg = format!("bind() failed on {host}:{port_u16} ({err})");
            if is_addr_in_use(&err) {
                msg.push_str(": the port is already in use, another server (gufo?) listens on it");
            }
            msg
        })?;
        let bound_port =
            std_listener.local_addr().map_err(|err| format!("getsockname() failed: {err}"))?.port();

        let runtime = Builder::new_multi_thread()
            .worker_threads(2)
            .thread_name("gufo-http")
            .enable_io()
            .enable_time()
            .build()
            .map_err(|err| format!("failed to start tokio runtime: {err}"))?;

        let (shutdown_tx, _) = watch::channel(false);

        Ok(Self {
            runtime,
            listener: Mutex::new(Some(std_listener)),
            port: bound_port,
            options: Arc::new(options),
            device_lost: device_lost.map(Arc::new),
            liveness: liveness.map(Arc::new),
            stopped: Arc::new(AtomicBool::new(false)),
            shutdown_tx,
            tracker: Arc::new(ConnectionTracker::new()),
        })
    }

    pub(crate) fn port(&self) -> u16 {
        self.port
    }

    pub(crate) fn run(&self) -> Result<(), String> {
        let std_listener = {
            let mut guard =
                self.listener.lock().map_err(|_| "listener lock poisoned".to_string())?;
            guard.take().ok_or_else(|| "HTTP server has already been run".to_string())?
        };

        let stopped = Arc::clone(&self.stopped);
        let shutdown_rx = self.shutdown_tx.subscribe();
        let tracker = Arc::clone(&self.tracker);
        let options = Arc::clone(&self.options);
        let device_lost = self.device_lost.clone();
        let handle = self.runtime.handle().clone();

        // rusty-gufo: the 100 ms device-loss poll runs on its own thread, a
        // timed wait that ends when `run` does, instead of a tokio interval
        // in the accept loop. A tokio timer also wakes the runtime's workers
        // and this thread's `block_on` on every tick (about 40 instead of 10
        // wakeups a second at idle), and idle wakeups lower the GPU clock.
        std::thread::scope(|scope| {
            let (_running, ended) = mpsc::channel::<()>();
            if let Some(cb) = device_lost {
                std::thread::Builder::new()
                    .name("gufo-http-device".into())
                    .spawn_scoped(scope, move || {
                        while ended.recv_timeout(Duration::from_millis(100))
                            == Err(RecvTimeoutError::Timeout)
                        {
                            let _ = cb.check();
                        }
                    })
                    .map_err(|err| format!("failed to start device-loss watcher: {err}"))?;
            }
            self.accept_loop(std_listener, stopped, shutdown_rx, tracker, options, handle)
        })
    }

    fn accept_loop(
        &self,
        std_listener: StdTcpListener,
        stopped: Arc<AtomicBool>,
        mut shutdown_rx: watch::Receiver<bool>,
        tracker: Arc<ConnectionTracker>,
        options: Arc<ConnectionOptions>,
        handle: tokio::runtime::Handle,
    ) -> Result<(), String> {
        let probes = Arc::new(LivenessProbes::default());
        self.runtime.block_on(async move {
            let listener = TcpListener::from_std(std_listener)
                .map_err(|err| format!("configure HTTP listener: {err}"))?;

            while !*shutdown_rx.borrow() && !stopped.load(Ordering::Acquire) {
                tokio::select! {
                    _ = shutdown_rx.changed() => {
                        break;
                    }
                    accepted = listener.accept() => {
                        let Ok((stream, peer_addr)) = accepted else {
                            if stopped.load(Ordering::Acquire) {
                                break;
                            }
                            continue;
                        };
                        if stopped.load(Ordering::Acquire) {
                            break;
                        }
                        match tracker.try_admit(options.max_connections) {
                            Some((conn_id, evict)) => {
                                let ctx = ConnectionContext {
                                    slot: Arc::new(ConnSlot::new(Arc::clone(&tracker), conn_id)),
                                    evict,
                                    shutdown: shutdown_rx.clone(),
                                    options: Arc::clone(&options),
                                    runtime: handle.clone(),
                                };
                                tokio::spawn(async move {
                                    serve_connection(stream, Some(peer_addr), ctx).await;
                                });
                            }
                            // No lane free: the connection may still be a
                            // liveness poll, which has to be answerable on a
                            // busy server, so it is judged outside the tracker,
                            // in a slot taken here - before the task exists -
                            // so the drain below can never miss it.
                            None => match probes.try_acquire() {
                                Some(slot) => {
                                    let liveness = self.liveness.clone();
                                    tokio::spawn(async move {
                                        serve_liveness_probe(stream, liveness, slot).await;
                                    });
                                }
                                None => {
                                    tokio::spawn(reject_overloaded(stream));
                                }
                            },
                        }
                    }
                }
            }
            // Like the joins of the C++ transport, return only once every
            // connection and the handlers it started have finished, so no
            // handler or device-loss hook outlives `run`.
            drop(listener);
            while !tracker.is_empty() || !probes.is_empty() {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            Ok(())
        })
    }

    pub(crate) fn stop(&self) {
        // Every connection task watches the shutdown flag and closes at once.
        if !self.stopped.swap(true, Ordering::AcqRel) {
            let _ = self.shutdown_tx.send(true);
        }
    }
}

impl Drop for GufoHttpServer {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reports `answer_bytes` as the answer length without writing, which is
    /// all the transport half of the contract can observe on its own.
    fn reporting(answer_bytes: usize) -> LivenessCallback {
        LivenessCallback(Box::new(move |_buf: &mut [u8]| answer_bytes))
    }

    #[test]
    fn answer_is_the_buffers_prefix_of_the_reported_length() {
        let mut buf = [7u8; 16];
        let base = buf.as_ptr();
        let callback = reporting(4);
        let answer = callback.answer(&mut buf).expect("an answer");
        assert_eq!(answer.len(), 4);
        assert!(std::ptr::eq(answer.as_ptr(), base));
    }

    #[test]
    fn no_answer_is_none_rather_than_an_empty_one() {
        // Returning 0 means "nothing composed", and the caller closes the poll
        // unanswered instead of inventing a reply.
        assert!(reporting(0).answer(&mut [0u8; 16]).is_none());
    }

    #[test]
    fn an_overstated_length_is_refused_not_truncated() {
        let mut buf = [0u8; 16];
        assert!(reporting(17).answer(&mut buf).is_none());
        assert!(reporting(usize::MAX).answer(&mut buf).is_none());
        assert_eq!(reporting(16).answer(&mut buf).map(<[u8]>::len), Some(16));
    }
}
