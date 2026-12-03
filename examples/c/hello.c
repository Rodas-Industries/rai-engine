/* Build: cc examples/c/hello.c -Icrates/rai-ffi/include -Ltarget/release -lrai_engine -o hello
 * Run:   LD_LIBRARY_PATH=target/release ./hello model.rai */
#include <stdio.h>
#include "rai.h"

static int on_event(void *user, const char *ev) {
  (void)user;
  printf("event: %s\n", ev);
  return 0;
}

int main(int argc, char **argv) {
  char *err = NULL;
  const char *path = argc > 1 ? argv[1] : "model.rai";
  rai_engine *e = rai_engine_new("{\"device\": {\"mode\": \"auto\"}}", &err);
  if (!e) { fprintf(stderr, "%s\n", err); rai_string_free(err); return 1; }
  char *info = rai_engine_load_model(e, "main", path, NULL, &err);
  if (!info) { fprintf(stderr, "%s\n", err); rai_string_free(err); rai_engine_free(e); return 1; }
  rai_string_free(info);
  char *out = rai_engine_run(e, "chat",
      "{\"messages\": [{\"role\": \"user\", \"content\": \"Bonjour !\"}], \"max_tokens\": 32}",
      on_event, NULL, &err);
  if (out) { printf("result: %s\n", out); rai_string_free(out); }
  else { fprintf(stderr, "%s\n", err); rai_string_free(err); }
  rai_engine_free(e);
  return 0;
}
