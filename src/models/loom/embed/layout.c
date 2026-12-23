// The Rust declarations of src/sys.rs against loom_text_embed.h, the verbatim
// C API: build.rs compiles this file (syntax only), so a header whose
// structures or functions differ from what the Rust side declares fails the
// build. The offsets and sizes here are the ones src/sys.rs asserts for its
// #[repr(C)] structures.

#include <stddef.h>
#include <stdint.h>

#include "loom_text_embed.h"

#define LAYOUT(type, size) \
  _Static_assert(sizeof(type) == (size), #type " size")
#define FIELD(type, field, offset) \
  _Static_assert(offsetof(type, field) == (offset), #type "." #field)
#define FUNCTION(name, pointer)                                            \
  _Static_assert(__builtin_types_compatible_p(__typeof__(&name), pointer), \
                 #name " signature")

_Static_assert(LOOM_TEXT_EMBED_ABI_VERSION == 2, "ABI version");

LAYOUT(loom_text_embed_options_t, 40);
FIELD(loom_text_embed_options_t, model_path, 0);
FIELD(loom_text_embed_options_t, preset, 8);
FIELD(loom_text_embed_options_t, device_uri, 16);
FIELD(loom_text_embed_options_t, memory_bytes, 24);
FIELD(loom_text_embed_options_t, rows, 32);
FIELD(loom_text_embed_options_t, checkpoints, 36);

LAYOUT(loom_text_embed_options_ex_t, 72);
FIELD(loom_text_embed_options_ex_t, struct_size, 0);
FIELD(loom_text_embed_options_ex_t, base, 8);
FIELD(loom_text_embed_options_ex_t, logits, 48);
FIELD(loom_text_embed_options_ex_t, elastic, 52);
FIELD(loom_text_embed_options_ex_t, row_context, 56);
FIELD(loom_text_embed_options_ex_t, span_capacity, 64);

LAYOUT(loom_text_embed_info_t, 280);
FIELD(loom_text_embed_info_t, model_id, 0);
FIELD(loom_text_embed_info_t, context_capacity, 256);
FIELD(loom_text_embed_info_t, prefill_capacity, 260);
FIELD(loom_text_embed_info_t, rows, 264);
FIELD(loom_text_embed_info_t, draft_depth, 268);
FIELD(loom_text_embed_info_t, max_epoch_spans, 272);
FIELD(loom_text_embed_info_t, max_images, 276);

LAYOUT(loom_text_embed_image_layout_t, 32);
FIELD(loom_text_embed_image_layout_t, block_size, 0);
FIELD(loom_text_embed_image_layout_t, fixed_bytes, 8);
FIELD(loom_text_embed_image_layout_t, page_bytes, 16);
FIELD(loom_text_embed_image_layout_t, supported, 24);

LAYOUT(loom_text_embed_checkpoint_info_t, 16);
FIELD(loom_text_embed_checkpoint_info_t, position, 0);
FIELD(loom_text_embed_checkpoint_info_t, source_position, 4);
FIELD(loom_text_embed_checkpoint_info_t, token, 8);
FIELD(loom_text_embed_checkpoint_info_t, has_prediction, 12);

LAYOUT(loom_text_embed_logits_info_t, 16);
FIELD(loom_text_embed_logits_info_t, supported, 0);
FIELD(loom_text_embed_logits_info_t, enabled, 4);
FIELD(loom_text_embed_logits_info_t, width, 8);
FIELD(loom_text_embed_logits_info_t, max_rows, 12);

LAYOUT(loom_text_embed_memory_t, 40);
FIELD(loom_text_embed_memory_t, device_bytes, 0);
FIELD(loom_text_embed_memory_t, state_tokens, 8);
FIELD(loom_text_embed_memory_t, free_tokens, 16);
FIELD(loom_text_embed_memory_t, page_bytes, 24);
FIELD(loom_text_embed_memory_t, block_size, 32);

LAYOUT(loom_text_embed_gpu_t, 40);
FIELD(loom_text_embed_gpu_t, target, 0);
FIELD(loom_text_embed_gpu_t, memory_bytes, 32);

typedef loom_text_embed_t E;
typedef loom_text_embed_request_t R;
typedef loom_text_embed_decoder_t D;
typedef loom_text_embed_checkpoint_t C;

FUNCTION(loom_text_embed_chat_prepare,
         int (*)(E*, const char*, size_t, int32_t*, size_t, size_t*, R**));
FUNCTION(loom_text_embed_checkpoint_export,
         int (*)(E*, const C*, uint8_t*, size_t, size_t*,
                 loom_text_embed_checkpoint_info_t*));
FUNCTION(loom_text_embed_checkpoint_import,
         int (*)(E*, const loom_text_embed_checkpoint_info_t*, const uint8_t*,
                 size_t, C**));
FUNCTION(loom_text_embed_checkpoint_release, void (*)(E*, C*));
FUNCTION(loom_text_embed_close, void (*)(E*));
FUNCTION(loom_text_embed_decode_batch, int (*)(E*, const uint32_t*, size_t));
FUNCTION(loom_text_embed_decode_batch_tokens,
         int (*)(E*, const uint32_t*, size_t, const int32_t*));
FUNCTION(loom_text_embed_decoder_feed,
         int (*)(D*, const int32_t*, size_t, char*, size_t, size_t*));
FUNCTION(loom_text_embed_decoder_free, void (*)(D*));
FUNCTION(loom_text_embed_decoder_open, int (*)(E*, D**));
FUNCTION(loom_text_embed_decoder_reset, int (*)(D*));
FUNCTION(loom_text_embed_detokenize,
         int (*)(E*, const int32_t*, size_t, char*, size_t, size_t*));
FUNCTION(loom_text_embed_error, const char* (*)(const E*));
FUNCTION(loom_text_embed_image_layout,
         void (*)(E*, loom_text_embed_image_layout_t*));
FUNCTION(loom_text_embed_info, void (*)(const E*, loom_text_embed_info_t*));
FUNCTION(loom_text_embed_is_stop_token, int (*)(const E*, int32_t));
FUNCTION(loom_text_embed_logits_info,
         void (*)(const E*, loom_text_embed_logits_info_t*));
FUNCTION(loom_text_embed_memory, void (*)(const E*, loom_text_embed_memory_t*));
FUNCTION(loom_text_embed_open_ex,
         int (*)(const loom_text_embed_options_ex_t*, E**, char*, size_t));
FUNCTION(loom_text_embed_output_close, int (*)(R*, char*, size_t, size_t*));
FUNCTION(loom_text_embed_output_feed,
         int (*)(R*, const char*, size_t, int, char*, size_t, size_t*));
FUNCTION(loom_text_embed_output_tools,
         int (*)(R*, int, char*, size_t, size_t*));
FUNCTION(loom_text_embed_output_withheld, int (*)(R*, char*, size_t, size_t*));
FUNCTION(loom_text_embed_query_gpu,
         int (*)(loom_text_embed_gpu_t*, char*, size_t));
FUNCTION(loom_text_embed_request_free, void (*)(R*));
FUNCTION(loom_text_embed_request_logits, int (*)(const R*));
FUNCTION(loom_text_embed_request_media,
         size_t (*)(const R*, uint32_t*, uint32_t*, size_t));
FUNCTION(loom_text_embed_request_project, int (*)(R*));
FUNCTION(loom_text_embed_row_begin,
         int (*)(E*, uint32_t, const R*, uint64_t, int));
FUNCTION(loom_text_embed_row_bind, int (*)(E*, uint32_t, const R*));
FUNCTION(loom_text_embed_row_decode, int (*)(E*, uint32_t));
FUNCTION(loom_text_embed_row_end, void (*)(E*, uint32_t));
FUNCTION(loom_text_embed_row_extend, int (*)(E*, uint32_t, uint64_t));
FUNCTION(loom_text_embed_row_extent, uint64_t (*)(E*, uint32_t));
FUNCTION(loom_text_embed_row_is_eos, int (*)(E*, uint32_t));
FUNCTION(loom_text_embed_row_is_logit, int (*)(E*, uint32_t));
FUNCTION(loom_text_embed_row_logits,
         int (*)(E*, uint32_t, float*, size_t, size_t*));
FUNCTION(loom_text_embed_row_pin, int (*)(E*, uint32_t, C**));
FUNCTION(loom_text_embed_row_position, uint64_t (*)(E*, uint32_t));
FUNCTION(loom_text_embed_row_prefill,
         int (*)(E*, uint32_t, const int32_t*, size_t));
FUNCTION(loom_text_embed_row_prefill_request,
         int (*)(E*, uint32_t, R*, size_t, size_t, int));
FUNCTION(loom_text_embed_row_reset, int (*)(E*, uint32_t));
FUNCTION(loom_text_embed_row_restore, int (*)(E*, uint32_t, const C*, int*));
FUNCTION(loom_text_embed_row_token, int32_t (*)(E*, uint32_t));
FUNCTION(loom_text_embed_tokenize,
         int (*)(E*, const char*, size_t, int, int32_t*, size_t, size_t*));
FUNCTION(loom_text_embed_verify_batch,
         int (*)(E*, const uint32_t*, size_t, const uint32_t*, int32_t*,
                 uint32_t*, uint32_t*));
FUNCTION(loom_text_embed_verify_batch_drafts,
         int (*)(E*, const uint32_t*, size_t, const uint32_t*, const int32_t*,
                 const uint32_t*, int32_t*, uint32_t*, uint32_t*));
FUNCTION(loom_text_embed_vocabulary_size, int32_t (*)(E*));
