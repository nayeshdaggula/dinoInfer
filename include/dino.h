/* dino: a small inference engine for language models on edge devices.
 *
 * Link against libdino.a or libdino.dylib / libdino.so, built with
 *     cargo build --release
 * A model folder holds config.json, tokenizer.json and the weight files made
 * by `dino quantize`.
 *
 * An engine is used from one thread at a time. Functions report failure
 * through their return value; dino_last_error() then says why.
 */
#ifndef DINO_H
#define DINO_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct dino_engine dino_engine;

/* Receives each piece of generated text as it is produced, UTF-8, valid only
 * during the call. Return 0 to stop generating, anything else to continue. */
typedef int (*dino_on_text)(const char *text, void *user);

/* Load a model. weights is "f32", "q8", "q4" or "mix". context is the most
 * tokens a conversation may hold. small_cache non-zero keeps the
 * conversation's memory at 8 bits, about a quarter of the size.
 * Returns NULL on failure. */
dino_engine *dino_load(const char *model_dir, const char *weights, int context, int small_cache);

/* Free an engine. NULL is ignored. */
void dino_free(dino_engine *engine);

/* Continue prompt as plain text. temperature 0 always takes the most likely
 * token. on_text may be NULL. Returns the bytes of text generated, -1 on failure. */
int dino_complete(dino_engine *engine, const char *prompt, int max_tokens, float temperature,
                  dino_on_text on_text, void *user);

/* Reply to a conversation of count messages, given as parallel arrays of
 * roles ("system", "user", "assistant") and contents, using the model's own
 * chat template. Calling again with the same messages plus new ones reuses
 * the work already done. Returns the bytes of text generated, -1 on failure. */
int dino_chat(dino_engine *engine, const char *const *roles, const char *const *contents, int count,
              int max_tokens, float temperature, dino_on_text on_text, void *user);

/* Set how tokens are chosen in later calls. top_p 1 and top_k 0 keep every
 * token in play. repeat_penalty above 1 discourages repeating recent tokens,
 * which small models are prone to; 1 turns it off. Returns 0, -1 on failure. */
int dino_set_sampling(dino_engine *engine, float top_p, int top_k, float repeat_penalty,
                      unsigned long long seed);

/* Keep finished work in a folder between runs: the state after each prompt,
 * so a later run starting with the same text skips it, and the encoding of
 * each picture. NULL turns this off. The folder is kept under max_megabytes
 * by deleting the least recently used files; 0 keeps the default of 1024.
 * Returns 0, -1 on failure. */
int dino_set_cache_dir(dino_engine *engine, const char *dir, int max_megabytes);

/* Non-zero makes later calls produce only a valid JSON object or array and
 * stop when it is complete. The model chooses the content; the form is
 * guaranteed. Ask for JSON in the prompt as well. Returns 0, -1 on failure. */
int dino_set_json(dino_engine *engine, int on);

/* Read and encode count picture files (png or jpeg) for the conversation, for
 * models that take pictures. They go with the first user message of later
 * dino_chat calls, in order; several pictures can be the frames of a video.
 * A count of 0 removes them. Returns the tokens the pictures take, -1 on failure. */
int dino_attach_pictures(dino_engine *engine, const char *const *paths, int count);

/* Why the last call on this thread failed; empty if it succeeded. Valid
 * until the next call on the same thread. */
const char *dino_last_error(void);

#ifdef __cplusplus
}
#endif

#endif
