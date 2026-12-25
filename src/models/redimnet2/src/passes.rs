//! What the models of speaker prints share around their networks: passes one
//! after the other on buffers that are kept, and prints of recordings of any
//! length. TitaNet's port uses them too.

use std::sync::{Mutex, MutexGuard};

use gufo_core::cancellable_gate::CancellableGate;
use gufo_nemotron_asr::model::Error;

use crate::dense::{Result, failed};

/// The buffers `D` of the one pass that computes at a time.
pub struct Passes<D> {
    /// `None` before the first pass, during one and after a failed one.
    device: Mutex<Option<D>>,
    /// Passes compute in the order callers ask.
    gate: CancellableGate,
}

impl<D> Default for Passes<D> {
    fn default() -> Self {
        Self { device: Mutex::new(None), gate: CancellableGate::default() }
    }
}

impl<D> Passes<D> {
    fn device(&self) -> MutexGuard<'_, Option<D>> {
        self.device.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Computes `pass` on the buffers of an earlier one, or on `new` ones
    /// when those do not fit.
    pub fn run<T>(
        &self,
        cancelled: &dyn Fn() -> bool,
        fits: impl Fn(&D) -> bool,
        new: impl FnOnce() -> Result<D>,
        pass: impl FnOnce(&mut D) -> Result<T>,
    ) -> Result<T> {
        let _lease = match self.gate.acquire(cancelled) {
            Ok(lease) => lease,
            Err(_) if cancelled() => return Err(Error::Cancelled),
            Err(error) => return Err(failed(error)),
        };
        // After a failure the stream may be broken: the buffers are dropped.
        let taken = self.device().take().filter(fits);
        let mut device = match taken {
            Some(device) => device,
            None => new()?,
        };
        let result = pass(&mut device)?;
        *self.device() = Some(device);
        Ok(result)
    }
}

/// `values` scaled to length 1.
fn unit(mut values: Vec<f32>) -> Vec<f32> {
    let length = values.iter().map(|value| value * value).sum::<f32>().sqrt();
    if length > 0.0 {
        values.iter_mut().for_each(|value| *value /= length);
    }
    values
}

/// The print of a recording of any length, of length 1, from the network's
/// outputs for `part`s of it. A clip of fewer than `shortest` samples is
/// repeated up to there; a recording of more than `longest` is heard in parts
/// of equal length, whose prints are averaged.
pub fn print_of_parts(
    samples: &[f32],
    shortest: usize,
    longest: usize,
    part: impl Fn(&[f32]) -> Result<Vec<f32>>,
) -> Result<Vec<f32>> {
    if samples.is_empty() {
        return Err(failed("no audio"));
    }
    if samples.len() < shortest {
        let repeated: Vec<f32> = samples.iter().copied().cycle().take(shortest).collect();
        return part(&repeated).map(unit);
    }
    let parts = samples.len().div_ceil(longest);
    let at = |index: usize| samples.len() * index / parts;
    let mut sum = unit(part(&samples[..at(1)])?);
    for index in 1..parts {
        let print = unit(part(&samples[at(index)..at(index + 1)])?);
        sum.iter_mut().zip(print).for_each(|(sum, value)| *sum += value);
    }
    Ok(unit(sum))
}
