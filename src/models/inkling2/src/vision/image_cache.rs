//! Reuse of images across requests (`image_cache.hpp`): a conversation sends
//! its images again with every turn, and a prompt the prefix cache cannot
//! serve encodes them again. Both stages are deterministic, so a reused
//! result is the one a new decode or encode would produce, byte for byte.

use std::collections::VecDeque;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::{Arc, Mutex, MutexGuard};

use gufo_core::image::Image;
use gufo_hip::DeviceTensor;
use sha2::{Digest, Sha256};

/// SHA-256 of an image's size and pixels.
pub type ImageDigest = [u8; 32];

/// An uploaded image after decoding (and the low-detail shrink): its RGB
/// pixels and the SHA-256 of its size and pixels (`DecodedImage`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedImage {
    pub pixels: Image,
    pub digest: ImageDigest,
}

impl DecodedImage {
    /// The image with its digest: SHA-256 over width and height as two
    /// native-endian `u64`, then the pixels (runner.cpp's `PreparePrompt`).
    pub fn new(pixels: Image) -> Self {
        let mut h = Sha256::new();
        h.update(u64::from(pixels.width).to_ne_bytes());
        h.update(u64::from(pixels.height).to_ne_bytes());
        h.update(&pixels.pixels);
        Self { digest: h.finalize().into(), pixels }
    }
}

/// What the rows store counts against its budget.
pub trait RowBytes {
    fn bytes(&self) -> usize;
}

/// The encoder's output for one image (`ImageRows`): `count` rows of `dim`
/// floats (2304), immutable, readable on every stream; freed when the last
/// holder (the cache or a prompt) drops it.
pub struct ImageRows {
    pub rows: DeviceTensor<f32>,
    pub count: usize,
    pub dim: usize,
    /// The token grid (raster order).
    pub tok_w: usize,
    pub tok_h: usize,
}

impl RowBytes for ImageRows {
    fn bytes(&self) -> usize {
        self.rows.len() * size_of::<f32>()
    }
}

struct DecodedEntry {
    key: u64,
    low: bool,
    bytes: Arc<Vec<u8>>,
    image: Arc<DecodedImage>,
    cost: usize,
}

struct RowsEntry<R> {
    digest: ImageDigest,
    rows: Arc<R>,
}

struct Inner<R> {
    /// Most recently used first.
    decoded: VecDeque<DecodedEntry>,
    rows: VecDeque<RowsEntry<R>>,
    decoded_bytes: usize,
    rows_bytes: usize,
}

/// Two least-recently-used stores with byte budgets (`ImageCache`).
/// Eviction drops only the cache's reference: a prompt still using an entry
/// keeps it alive.
pub struct ImageCache<R = ImageRows> {
    decoded_budget: usize,
    rows_budget: usize,
    inner: Mutex<Inner<R>>,
}

/// The C++ budgets of decoded pixels (host memory) and encoder rows (device
/// memory): `kDecodedBytes`, `kRowsBytes`.
pub const DECODED_BYTES: usize = 128 << 20;
pub const ROWS_BYTES: usize = 256 << 20;

impl<R> Default for ImageCache<R> {
    fn default() -> Self {
        Self::new(DECODED_BYTES, ROWS_BYTES)
    }
}

impl<R> ImageCache<R> {
    /// A cache of `decoded_budget` bytes of encoded and decoded images and
    /// `rows_budget` bytes of rows.
    pub fn new(decoded_budget: usize, rows_budget: usize) -> Self {
        Self {
            decoded_budget,
            rows_budget,
            inner: Mutex::new(Inner {
                decoded: VecDeque::new(),
                rows: VecDeque::new(),
                decoded_bytes: 0,
                rows_bytes: 0,
            }),
        }
    }
}

impl<R: RowBytes> ImageCache<R> {
    fn lock(&self) -> MutexGuard<'_, Inner<R>> {
        self.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// The decoded image of `bytes` at `low` detail, from the cache or from
    /// `decode` (`Decoded`). Entries are matched on the exact bytes; decoding
    /// runs outside the lock.
    pub fn decoded<E>(
        &self,
        bytes: &Arc<Vec<u8>>,
        low: bool,
        decode: impl FnOnce() -> Result<Arc<DecodedImage>, E>,
    ) -> Result<Arc<DecodedImage>, E> {
        let mut hasher = DefaultHasher::new();
        bytes.as_slice().hash(&mut hasher);
        let key = hasher.finish() ^ if low { 0x9e37_79b9_7f4a_7c15 } else { 0 };
        let matches = |e: &DecodedEntry| {
            e.key == key && e.low == low && (Arc::ptr_eq(&e.bytes, bytes) || e.bytes == *bytes)
        };
        if let Some(image) = Self::promote_decoded(&mut self.lock(), matches) {
            return Ok(image);
        }
        let image = decode()?;
        let cost = bytes.len() + image.pixels.pixels.len();
        let mut inner = self.lock();
        // A concurrent miss of the same image may have stored it meanwhile.
        if let Some(cached) = Self::promote_decoded(&mut inner, matches) {
            return Ok(cached);
        }
        if cost <= self.decoded_budget {
            inner.decoded.push_front(DecodedEntry {
                key,
                low,
                bytes: bytes.clone(),
                image: image.clone(),
                cost,
            });
            inner.decoded_bytes += cost;
            while inner.decoded_bytes > self.decoded_budget {
                let Some(evicted) = inner.decoded.pop_back() else { break };
                inner.decoded_bytes -= evicted.cost;
            }
        }
        Ok(image)
    }

    fn promote_decoded(
        inner: &mut Inner<R>,
        matches: impl Fn(&DecodedEntry) -> bool,
    ) -> Option<Arc<DecodedImage>> {
        let at = inner.decoded.iter().position(matches)?;
        let entry = inner.decoded.remove(at)?;
        let image = entry.image.clone();
        inner.decoded.push_front(entry);
        Some(image)
    }

    /// The rows of the image with `digest`, if cached (`FindRows`).
    pub fn find_rows(&self, digest: &ImageDigest) -> Option<Arc<R>> {
        let mut inner = self.lock();
        let at = inner.rows.iter().position(|e| e.digest == *digest)?;
        let entry = inner.rows.remove(at)?;
        let rows = entry.rows.clone();
        inner.rows.push_front(entry);
        Some(rows)
    }

    /// Keeps `rows` for `digest` (`PutRows`); rows larger than the budget are
    /// not kept. Evicted rows are released after the lock.
    pub fn put_rows(&self, digest: ImageDigest, rows: Arc<R>) {
        let cost = rows.bytes();
        if cost > self.rows_budget {
            return;
        }
        let mut evicted = Vec::new();
        {
            let mut inner = self.lock();
            inner.rows.push_front(RowsEntry { digest, rows });
            inner.rows_bytes += cost;
            while inner.rows_bytes > self.rows_budget {
                let Some(entry) = inner.rows.pop_back() else { break };
                inner.rows_bytes -= entry.rows.bytes();
                evicted.push(entry);
            }
        }
        drop(evicted);
    }

    /// Entries and bytes of both stores: (decoded images, their bytes, rows,
    /// their bytes).
    pub fn usage(&self) -> (usize, usize, usize, usize) {
        let inner = self.lock();
        (inner.decoded.len(), inner.decoded_bytes, inner.rows.len(), inner.rows_bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct FakeRows(usize);

    impl RowBytes for FakeRows {
        fn bytes(&self) -> usize {
            self.0
        }
    }

    fn decoded(shade: u8, w: u32, h: u32) -> Arc<DecodedImage> {
        let pixels = vec![shade; (w * h * 3) as usize];
        Arc::new(DecodedImage::new(Image { width: w, height: h, pixels }))
    }

    #[test]
    fn digests_cover_size_and_pixels() {
        let a = decoded(7, 4, 6);
        let b = decoded(7, 6, 4);
        let c = decoded(8, 4, 6);
        assert_ne!(a.digest, b.digest);
        assert_ne!(a.digest, c.digest);
        assert_eq!(a.digest, decoded(7, 4, 6).digest);
        // width, height (u64, native endian), pixels
        let mut h = Sha256::new();
        h.update(4u64.to_ne_bytes());
        h.update(6u64.to_ne_bytes());
        h.update([7u8; 72]);
        assert_eq!(a.digest, <[u8; 32]>::from(h.finalize()));
    }

    #[test]
    fn decoded_images_are_reused_by_bytes_and_detail() {
        let cache = ImageCache::<FakeRows>::default();
        let bytes = Arc::new(vec![1u8, 2, 3]);
        let mut calls = 0;
        let mut get = |bytes: &Arc<Vec<u8>>, low: bool| {
            cache
                .decoded(bytes, low, || {
                    calls += 1;
                    Ok::<_, ()>(decoded(calls as u8, 2, 2))
                })
                .expect("decoded")
        };
        let first = get(&bytes, false);
        assert!(Arc::ptr_eq(&first, &get(&Arc::new(vec![1, 2, 3]), false)));
        let low = get(&bytes, true);
        assert!(!Arc::ptr_eq(&first, &low));
        assert!(Arc::ptr_eq(&first, &get(&bytes, false)));
        let other = get(&Arc::new(vec![1, 2, 4]), false);
        assert!(!Arc::ptr_eq(&first, &other));
        assert_eq!(calls, 3);
        assert_eq!(cache.usage().0, 3);
        // A failed decode is not stored.
        let failed = cache.decoded(&Arc::new(vec![9]), false, || Err("bad"));
        assert_eq!(failed.err(), Some("bad"));
        assert_eq!(cache.usage(), (3, 3 * 3 + 3 * 12, 0, 0));
    }

    #[test]
    fn decoded_images_beyond_the_budget_evict_the_oldest() {
        // Room for ten 16 x 16 images (768 pixel bytes and one encoded).
        let cache = ImageCache::<FakeRows>::new(10 * 769 + 500, ROWS_BYTES);
        let side = 16u32;
        let images: Vec<_> =
            (0..12u8).map(|i| (Arc::new(vec![i]), decoded(i, side, side))).collect();
        for (bytes, image) in &images {
            cache.decoded(bytes, false, || Ok::<_, ()>(image.clone())).expect("decoded");
        }
        let (count, bytes, _, _) = cache.usage();
        assert_eq!((count, bytes), (10, 10 * 769));
        // The two oldest went: asking again decodes.
        let mut decoded_again = false;
        cache
            .decoded(&images[0].0, false, || {
                decoded_again = true;
                Ok::<_, ()>(images[0].1.clone())
            })
            .expect("decoded");
        assert!(decoded_again);
        // An image larger than the budget is returned but not kept.
        let huge = decoded(1, 64, 64);
        let got = cache.decoded(&Arc::new(vec![200]), false, || Ok::<_, ()>(huge.clone()));
        assert!(got.is_ok_and(|g| Arc::ptr_eq(&g, &huge)));
        assert_eq!(cache.usage().0, 10);
    }

    #[test]
    fn rows_are_least_recently_used_within_their_budget() {
        let cache = ImageCache::<FakeRows>::default();
        let mb = 1 << 20;
        let digest = |i: u8| [i; 32];
        for i in 0..3 {
            cache.put_rows(digest(i), Arc::new(FakeRows(100 * mb)));
        }
        // 300 MiB > 256 MiB (the C++ budget): the first went.
        assert!(cache.find_rows(&digest(0)).is_none());
        assert!(cache.find_rows(&digest(1)).is_some());
        // 1 is now the most recent; adding one evicts 2.
        cache.put_rows(digest(3), Arc::new(FakeRows(100 * mb)));
        assert!(cache.find_rows(&digest(2)).is_none());
        assert!(cache.find_rows(&digest(1)).is_some());
        assert_eq!(cache.usage().2, 2);
        // Rows over the whole budget are not kept.
        cache.put_rows(digest(9), Arc::new(FakeRows(257 * mb)));
        assert!(cache.find_rows(&digest(9)).is_none());
        // A prompt's reference outlives eviction.
        let held = cache.find_rows(&digest(3)).expect("rows");
        cache.put_rows(digest(4), Arc::new(FakeRows(200 * mb)));
        assert!(cache.find_rows(&digest(3)).is_none());
        assert_eq!(held.bytes(), 100 * mb);
    }
}
