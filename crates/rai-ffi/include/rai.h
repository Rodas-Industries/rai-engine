/*
 * rai-engine C ABI (ABI version 1).
 *
 * Conventions
 *  - Strings are UTF-8 and NUL-terminated. Requests and results are JSON.
 *  - Every `char*` returned by the library must be released with rai_string_free().
 *  - On failure, functions return NULL (pointers) or non-zero (int) and, when
 *    `err` is not NULL, set *err to {"code": "...", "message": "..."}.
 *  - Engines are thread-safe: several threads may call rai_engine_run() on the
 *    same engine. Tokenizers are read-only and thread-safe. Chunk writers are not.
 *  - Streaming callbacks may be invoked from an engine worker thread, one call
 *    at a time; return 0 to continue, non-zero to cancel the request.
 *
 * SPDX-License-Identifier: MIT
 */
#ifndef RAI_H
#define RAI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RAI_ABI_VERSION 1
#define RAI_CHUNK_MAX_TOKENS 5410000

typedef struct RaiEngine rai_engine;
typedef struct RaiTokenizer rai_tokenizer;
typedef struct RaiChunkWriter rai_chunk_writer;

typedef struct RaiPipelineCtx rai_pipeline_ctx;

typedef int (*rai_event_cb)(void *user, const char *event_json);
/* A pipeline (kind = "plugin" task). Call rai_pipeline_set_result() then return 0,
 * or return non-zero (optionally after rai_pipeline_set_error()). May run on an
 * engine worker thread; `ctx` is only valid during the call. */
typedef int (*rai_pipeline_cb)(void *user, rai_pipeline_ctx *ctx, const char *request_json);

/* general */
const char *rai_version(void);
uint32_t rai_abi_version(void);
void rai_string_free(char *s);
char *rai_devices(void);

/* engine */
rai_engine *rai_engine_new(const char *config_json, char **err);
void rai_engine_free(rai_engine *e);
char *rai_engine_load_model(const rai_engine *e, const char *name, const char *path, const char *options_json, char **err);
int rai_engine_unload_model(const rai_engine *e, const char *name, char **err);
int rai_engine_rename_model(const rai_engine *e, const char *from, const char *to, char **err);
char *rai_engine_info(const rai_engine *e, char **err);
char *rai_engine_run(const rai_engine *e, const char *task, const char *request_json, rai_event_cb cb, void *user, char **err);

/* pipelines (custom code as tasks) */
int rai_engine_register_pipeline(const rai_engine *e, const char *name, rai_pipeline_cb cb, void *user, char **err);
int rai_engine_unregister_pipeline(const rai_engine *e, const char *name, char **err);
/* ops: task, hidden, head, generate, logprob, tensor, config, params, model */
char *rai_pipeline_call(rai_pipeline_ctx *ctx, const char *op, const char *args_json, char **err);
int rai_pipeline_set_result(rai_pipeline_ctx *ctx, const char *result_json, char **err);
int rai_pipeline_set_error(rai_pipeline_ctx *ctx, const char *message);
int rai_pipeline_emit(rai_pipeline_ctx *ctx, const char *event_json);

/* model files */
char *rai_model_convert(const char *src, const char *dst, const char *options_json, char **err);
char *rai_model_inspect(const char *path, char **err);
char *rai_model_init(const char *path, const char *options_json, char **err);
char *rai_model_preset(const char *name, char **err);
char *rai_preprocess(const char *request_json, char **err);
char *rai_task_specs(const char *overrides_json, char **err);

/* tokenizer */
rai_tokenizer *rai_tokenizer_load(const char *json_or_path, char **err);
rai_tokenizer *rai_tokenizer_train(const char *options_json, char **err);
void rai_tokenizer_free(rai_tokenizer *t);
char *rai_tokenizer_to_json(const rai_tokenizer *t, char **err);
size_t rai_tokenizer_vocab_size(const rai_tokenizer *t);
int rai_tokenizer_encode(const rai_tokenizer *t, const char *text, int allow_special, uint32_t **ids, size_t *n, char **err);
char *rai_tokenizer_decode(const rai_tokenizer *t, const uint32_t *ids, size_t n, int render_special, char **err);
void rai_ids_free(uint32_t *ids, size_t n);
void rai_u64_free(uint64_t *p, size_t n);

/* Zstd token chunks (<= RAI_CHUNK_MAX_TOKENS tokens each) */
size_t rai_chunk_max_tokens(void);
rai_chunk_writer *rai_chunk_writer_open(const char *dir, const rai_tokenizer *t, const char *options_json, char **err);
int rai_chunk_writer_push_ids(rai_chunk_writer *w, const uint32_t *ids, size_t n, char **err);
int rai_chunk_writer_push_text(rai_chunk_writer *w, const char *text, char **err);
char *rai_chunk_writer_finish(rai_chunk_writer *w, char **err);
int rai_chunk_read(const char *path, uint32_t **ids, size_t *n, uint64_t **doc_offsets, size_t *n_offsets, char **err);

#ifdef __cplusplus
}
#endif

#endif /* RAI_H */
