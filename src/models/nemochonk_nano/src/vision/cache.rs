//! Images of recent requests (`vision/nemochonk_vision_cache.hpp`): the
//! decoded ones by the SHA-256 of their bytes, on the host, and their encoder
//! rows, on the device. The least recently used go first.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use gufo_core::image::Image;
use gufo_hip::DeviceTensor;

use super::image::ImageGrid;

/// SHA-256 of an uploaded image's bytes.
pub type ImageDigest = [u8; 32];

/// Bytes of decoded pixels kept (`kDecodedBytes`).
const DECODED_BYTES: usize = 128 << 20;
/// Bytes of encoder rows kept (`kRowsBytes`): about seven of the largest
/// images.
pub(crate) const ROWS_BYTES: usize = 256 << 20;

/// An image as the template and the encoder see it (`DecodedImage`).
pub struct DecodedImage {
    pub digest: ImageDigest,
    pub image: Image,
    pub grid: ImageGrid,
}

/// The encoder's rows of one image, `[grid.embeddings()][3072]`
/// (`ImageRows`).
pub struct ImageRows {
    pub rows: DeviceTensor<f32>,
    pub grid: ImageGrid,
}

/// Values by digest, the most recently used first, within a budget of
/// bytes.
struct Recent<T> {
    entries: VecDeque<(ImageDigest, Arc<T>, usize)>,
    bytes: usize,
    limit: usize,
}

impl<T> Recent<T> {
    fn new(limit: usize) -> Self {
        Self { entries: VecDeque::new(), bytes: 0, limit }
    }

    fn find(&mut self, digest: &ImageDigest) -> Option<Arc<T>> {
        let at = self.entries.iter().position(|(key, ..)| key == digest)?;
        let entry = self.entries.remove(at)?;
        let value = Arc::clone(&entry.1);
        self.entries.push_front(entry);
        Some(value)
    }

    /// Keeps `value`, unless it alone exceeds the budget or is here already.
    /// Returns what gave way to it.
    #[must_use]
    fn put(&mut self, digest: ImageDigest, value: Arc<T>, bytes: usize) -> Vec<Arc<T>> {
        let mut evicted = Vec::new();
        if bytes > self.limit || self.find(&digest).is_some() {
            return evicted;
        }
        self.entries.push_front((digest, value, bytes));
        self.bytes += bytes;
        while self.bytes > self.limit
            && let Some((_, value, bytes)) = self.entries.pop_back()
        {
            self.bytes -= bytes;
            evicted.push(value);
        }
        evicted
    }
}

/// `ImageCache`.
pub(crate) struct ImageCache {
    decoded: Mutex<Recent<DecodedImage>>,
    rows: Mutex<Recent<ImageRows>>,
}

fn lock<T>(recent: &Mutex<Recent<T>>) -> MutexGuard<'_, Recent<T>> {
    recent.lock().unwrap_or_else(PoisonError::into_inner)
}

impl ImageCache {
    pub fn new() -> Self {
        Self {
            decoded: Mutex::new(Recent::new(DECODED_BYTES)),
            rows: Mutex::new(Recent::new(ROWS_BYTES)),
        }
    }

    /// The image with `digest`, from the cache or from `decode`, which runs
    /// outside the lock.
    pub fn decoded<E>(
        &self,
        digest: &ImageDigest,
        decode: impl FnOnce() -> Result<DecodedImage, E>,
    ) -> Result<Arc<DecodedImage>, E> {
        if let Some(hit) = lock(&self.decoded).find(digest) {
            return Ok(hit);
        }
        let image = Arc::new(decode()?);
        let bytes = image.image.pixels.len();
        drop(lock(&self.decoded).put(*digest, Arc::clone(&image), bytes));
        Ok(image)
    }

    pub fn find_rows(&self, digest: &ImageDigest) -> Option<Arc<ImageRows>> {
        lock(&self.rows).find(digest)
    }

    pub fn put_rows(&self, digest: &ImageDigest, rows: Arc<ImageRows>) {
        let bytes = rows.rows.len() * size_of::<f32>();
        // Freeing device memory waits for the device: not under the lock.
        let evicted = lock(&self.rows).put(*digest, rows, bytes);
        drop(evicted);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_least_recently_used_value_goes_first() {
        let mut recent = Recent::new(100);
        for key in 0..2 {
            assert!(recent.put([key; 32], Arc::new(key), 40).is_empty());
        }
        assert_eq!(recent.find(&[0; 32]).as_deref(), Some(&0));
        let evicted = recent.put([2; 32], Arc::new(2), 40);
        assert_eq!(evicted, [Arc::new(1)]);
        assert_eq!((recent.bytes, recent.entries.len()), (80, 2));
    }

    #[test]
    fn a_value_is_kept_once_and_within_the_budget() {
        let mut recent = Recent::new(100);
        assert!(recent.put([0; 32], Arc::new(0), 101).is_empty());
        assert!(recent.find(&[0; 32]).is_none());
        for value in [1, 2] {
            assert!(recent.put([1; 32], Arc::new(value), 60).is_empty());
        }
        assert_eq!(recent.find(&[1; 32]).as_deref(), Some(&1));
        assert_eq!(recent.bytes, 60);
    }
}
