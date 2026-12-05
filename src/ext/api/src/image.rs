//! Image input: an engine encodes the images of a prompt into embeddings;
//! the host decides when, and hands them to the pass that reaches them.

use std::sync::Arc;

use gufo_core::text::{NoPromptContext, PromptContext, Result};

/// Where an image's rows stand in the prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageSpan {
    /// The position of its first row.
    pub offset: u32,
    pub rows: u32,
}

/// A prompt's images, travelling with its request as the runner's prompt
/// context.
pub trait ImagePrompt: PromptContext {
    /// The images in prompt order.
    fn images(&self) -> &[ImageSpan];
}

impl ImagePrompt for NoPromptContext {
    fn images(&self) -> &[ImageSpan] {
        &[]
    }
}

/// An encoder call's result.
pub enum Encode<J, E> {
    /// Stopped at a yield between two of the encoder's blocks.
    Paused(J),
    Done(Arc<E>),
}

pub trait ImageInput: Send + Sync + 'static {
    type Prompt: ImagePrompt;
    /// An encoding stopped at a yield.
    type Job: Send + 'static;
    /// What a pass takes for the image's rows ([`PassImage`](crate::PassImage)).
    type Embedding: Send + Sync + 'static;

    /// Encodes image `image` of `prompt`; with `yields`, it may stop
    /// between the encoder's blocks so other states decode meanwhile.
    fn begin_encode(
        &self,
        prompt: &Self::Prompt,
        image: usize,
        yields: bool,
    ) -> Result<Encode<Self::Job, Self::Embedding>>;
    fn resume_encode(&self, job: Self::Job) -> Result<Encode<Self::Job, Self::Embedding>>;
}

/// The image input of text-only engines.
pub enum NoImages {}

impl ImageInput for NoImages {
    type Prompt = NoPromptContext;
    type Job = NoImages;
    type Embedding = NoImages;

    fn begin_encode(
        &self,
        _prompt: &NoPromptContext,
        _image: usize,
        _yields: bool,
    ) -> Result<Encode<NoImages, NoImages>> {
        match *self {}
    }

    fn resume_encode(&self, job: NoImages) -> Result<Encode<NoImages, NoImages>> {
        match job {}
    }
}
