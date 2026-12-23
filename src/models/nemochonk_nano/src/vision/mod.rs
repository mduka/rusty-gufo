//! Image input: Mistral's Pixtral encoder and projector from the BF16
//! mmproj (`vision/`), and the images of recent requests.

mod cache;
mod encoder;
mod image;
mod projector;

pub use cache::{DecodedImage, ImageDigest, ImageRows};
pub(crate) use cache::{ImageCache, ROWS_BYTES};
pub use encoder::VisionEncoder;
pub use image::{
    CELL_PIXELS, ImageGrid, MAX_GRID_SIDE, MAX_IMAGE_SIZE, PATCH_SIZE, SPATIAL_MERGE,
    composite_on_white, decode_image, plan_grid, preprocess, resize_area,
};
pub use projector::Projector;
