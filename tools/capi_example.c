/* Example and smoke test for the C interface.
 *
 *   cargo build --release
 *   cc -Iinclude tools/capi_example.c -Ltarget/release -ldino -o target/capi_example
 *   DYLD_LIBRARY_PATH=target/release target/capi_example models/SmolLM2-135M-Instruct q8
 * With a picture model, add a picture file to also test pictures.
 *
 * Exits 0 only if every step behaved as expected.
 */
#include <stdio.h>
#include <string.h>

#include "dino.h"

struct seen {
    int pieces;
    int stop_after; /* 0 = never stop */
    char text[4096];
};

static int on_text(const char *text, void *user) {
    struct seen *s = user;
    s->pieces++;
    strncat(s->text, text, sizeof s->text - strlen(s->text) - 1);
    fputs(text, stdout);
    fflush(stdout);
    return s->stop_after == 0 || s->pieces < s->stop_after;
}

#define CHECK(ok, what)                                                        \
    do {                                                                       \
        if (!(ok)) {                                                           \
            fprintf(stderr, "\nFAIL: %s (%s)\n", what, dino_last_error());     \
            return 1;                                                          \
        }                                                                      \
    } while (0)

int main(int argc, char **argv) {
    if (argc != 3 && argc != 4) {
        fprintf(stderr, "usage: %s <model_dir> <f32|q8|q4|mix> [picture for a picture model]\n", argv[0]);
        return 2;
    }

    /* Failures are reported, not crashes. */
    CHECK(dino_load("/no/such/model", "q8", 512, 0) == NULL, "loading a missing model returns NULL");
    CHECK(strlen(dino_last_error()) > 0, "a failure leaves a reason");
    CHECK(dino_load(argv[1], "nonsense", 512, 0) == NULL, "unknown weights are refused");
    CHECK(dino_complete(NULL, "x", 4, 0, NULL, NULL) == -1, "a null engine is refused");
    dino_free(NULL);

    dino_engine *e = dino_load(argv[1], argv[2], 512, 1);
    CHECK(e != NULL, "loading the model");

    /* Settings: bad values are refused, good ones accepted. */
    CHECK(dino_set_sampling(e, 0.0f, 0, 1.0f, 1) == -1, "top_p of 0 is refused");
    CHECK(dino_set_sampling(e, 0.9f, 0, 0.5f, 1) == -1, "a repeat penalty below 1 is refused");
    CHECK(dino_set_sampling(e, 0.95f, 40, 1.1f, 7) == 0, "sampling settings are accepted");
    CHECK(dino_set_cache_dir(e, NULL, 0) == 0, "turning the cache folder off");

    /* Two-turn chat: the second call repeats the first messages and adds to them. */
    const char *roles[] = {"system", "user", "assistant", "user"};
    const char *contents[4] = {"You answer in one short sentence.", "What is the capital of France?", NULL,
                               "And of Italy?"};
    struct seen first = {0}, second = {0};
    printf("> %s\n", contents[1]);
    CHECK(dino_chat(e, roles, contents, 2, 40, 0, on_text, &first) > 0, "first chat turn");
    /* Facts are checked on the text model only; the tiny picture model is weaker at them. */
    int facts = argc == 3;
    CHECK(!facts || strstr(first.text, "Paris") != NULL, "first answer mentions Paris");
    contents[2] = first.text;
    printf("\n> %s\n", contents[3]);
    CHECK(dino_chat(e, roles, contents, 4, 40, 0, on_text, &second) > 0, "second chat turn");
    CHECK(!facts || strstr(second.text, "Rome") != NULL, "second answer mentions Rome");

    /* Stopping early from the callback. */
    struct seen cut = {.stop_after = 2};
    printf("\n> (plain completion, stopped after two pieces)\n");
    CHECK(dino_complete(e, "The days of the week are Monday,", 40, 0, on_text, &cut) > 0, "plain completion");
    CHECK(cut.pieces == 2, "the callback can stop generation");

    /* A prompt that cannot fit is an error, and the engine still works after. */
    char huge[6000];
    memset(huge, 'a', sizeof huge - 1);
    for (size_t i = 5; i < sizeof huge - 1; i += 6) huge[i] = ' ';
    huge[sizeof huge - 1] = 0;
    CHECK(dino_complete(e, huge, 4, 0, NULL, NULL) == -1, "an oversized prompt is refused");
    CHECK(dino_complete(e, "One, two,", 4, 0, NULL, NULL) > 0, "the engine works after a refused call");

    /* JSON mode: whatever the model says, the reply is one complete object or array. */
    if (facts) {
        const char *jr[] = {"user"};
        const char *jc[] = {"Describe a cat as a JSON object with the fields name and age."};
        struct seen doc = {0};
        CHECK(dino_set_json(e, 1) == 0, "turning JSON mode on");
        printf("\n> %s\n", jc[0]);
        CHECK(dino_chat(e, jr, jc, 1, 80, 0, on_text, &doc) > 0, "chat in JSON mode");
        size_t n = strlen(doc.text);
        CHECK(n >= 2 && (doc.text[0] == '{' || doc.text[0] == '[') && (doc.text[n - 1] == '}' || doc.text[n - 1] == ']'),
              "the reply starts and ends as a JSON document");
        CHECK(dino_set_json(e, 0) == 0, "turning JSON mode off");
    }

    /* Optional: a picture model and a picture file. */
    if (argc == 4) {
        const char *paths[] = {argv[3]};
        const char *r[] = {"user"};
        const char *c[] = {"What shape is in the picture?"};
        struct seen about = {0};
        int tokens = dino_attach_pictures(e, paths, 1);
        CHECK(tokens > 0, "attaching a picture");
        printf("\n> %s (picture: %d tokens)\n", c[0], tokens);
        CHECK(dino_chat(e, r, c, 1, 40, 0, on_text, &about) > 0, "chat about a picture");
        CHECK(strstr(about.text, "circle") != NULL, "the answer mentions the circle");
        CHECK(dino_attach_pictures(e, NULL, 0) == 0, "removing pictures");
    } else {
        const char *paths[] = {"/no/such/picture.png"};
        CHECK(dino_attach_pictures(e, paths, 1) == -1, "a text model refuses pictures");
    }

    dino_free(e);
    printf("\nall C interface checks passed\n");
    return 0;
}
