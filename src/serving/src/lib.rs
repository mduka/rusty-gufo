//! Text serving (`src/cli/serve` in C++): the component continuation cache
//! with its restart-safe disk tier, the runner pool that leases states to
//! requests and the single-owner scheduler that drives them.
//! On top: the HTTP transport, the OpenAI-compatible and llama.cpp routes,
//! and the audio, image, video, embeddings and rerank APIs over injectable
//! model services.

#![forbid(unsafe_code)]

pub mod arbiter;
pub mod asr_metrics;
pub mod asr_service;
pub mod audio_asr_api;
pub mod audio_asr_result;
pub mod audio_stream;
pub mod audio_tts_api;
pub mod audio_websocket;
pub mod backend;
pub mod chat_request;
pub mod component_text_cache;
pub mod continuation_types;
pub mod device_identity;
pub mod embedding_metrics;
pub mod embedding_service;
pub mod embeddings_api;
mod frontier_text;
pub mod generation_metrics;
pub mod generation_parse;
pub mod gpu_share;
pub mod http;
pub mod image_api;
pub mod image_service;
pub mod image_url;
pub mod known_speakers;
pub mod known_speakers_api;
pub mod layered_prefill;
pub mod logging;
pub mod logprobs;
pub mod metrics;
pub mod multipart;
pub mod openai_chat;
pub mod pool;
pub mod publication_wait;
pub mod rerank_api;
pub mod rerank_metrics;
pub mod rerank_service;
pub mod response_format;
pub mod sampling_request;
pub mod sched;
pub mod scheduled_backend;
pub mod scheduler;
pub mod sdapi;
pub mod selection_partitions;
pub mod speakers;
pub mod stop_sequences;
pub mod text_lora;
pub mod tool_dialects;
pub mod transcription_audio;
pub mod tts_service;
pub mod util;
pub mod video_api;
pub mod video_jobs;
pub mod voice_activity;
mod voices;
pub mod wav;
