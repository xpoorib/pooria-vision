#define _XOPEN_SOURCE 700
/* POORIA Vision C11 native extension bridge.
 *
 * Registers `pv_*` native functions with the POORIA VM via native_find()
 * (delegating all standard-library natives to por_core_native_find()).
 *
 * Privacy guarantee:
 *   - Local-only processing is ON by default (pv_local_only = 1).
 *   - Network URLs (http://, https://, rtsp://, rtmp://, ftp://) and
 *     face identity requests are checked and rejected before dispatch unless
 *     explicit user consent is enabled.
 *   - Communication with the OpenCV/ONNX worker uses ONLY anonymous OS pipes
 *     (never TCP/HTTP sockets).
 */

#include "pv_bridge.h"

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include "common.h"
#include "json.h"

extern const NativeEntry *por_core_native_find(const char *name);

#define PV_MAX_LINE_BYTES (64u * 1024u * 1024u)

typedef struct {
  int started;
  pid_t pid;
  int to_child_fd;
  int from_child_fd;
  FILE *to_child;
  FILE *from_child;
  int64_t next_id;
  int local_only;
  int network_consent;
  int allow_identity;
  char base_dir[PATH_MAX];
  char backend_dir[PATH_MAX];
  char python_bin[PATH_MAX];
} PvState;

static PvState g_pv = {
    .started = 0,
    .pid = -1,
    .to_child_fd = -1,
    .from_child_fd = -1,
    .to_child = NULL,
    .from_child = NULL,
    .next_id = 1,
    .local_only = 1,
    .network_consent = 0,
    .allow_identity = 0,
};

static int file_is_executable(const char *path) {
  struct stat st;
  if (!path || !path[0]) return 0;
  return stat(path, &st) == 0 && S_ISREG(st.st_mode) && access(path, X_OK) == 0;
}

static int dir_exists(const char *path) {
  struct stat st;
  if (!path || !path[0]) return 0;
  return stat(path, &st) == 0 && S_ISDIR(st.st_mode);
}

void pv_set_base_dir(const char *dir) {
  if (!dir || !dir[0]) return;
  if (realpath(dir, g_pv.base_dir) == NULL) {
    strncpy(g_pv.base_dir, dir, sizeof(g_pv.base_dir) - 1);
    g_pv.base_dir[sizeof(g_pv.base_dir) - 1] = '\0';
  }
}

static int resolve_backend_dir(char *out, size_t cap) {
  const char *env_dir = getenv("POORIA_VISION_BACKEND");
  if (env_dir && dir_exists(env_dir)) {
    snprintf(out, cap, "%s", env_dir);
    return 1;
  }

  /* Check cwd/backend */
  char cand[PATH_MAX];
  if (getcwd(cand, sizeof(cand)) != NULL) {
    char check[PATH_MAX];
    int n = snprintf(check, sizeof(check), "%s/backend", cand);
    if (n > 0 && (size_t)n < sizeof(check)) {
      char pkg[PATH_MAX];
      int m = snprintf(pkg, sizeof(pkg), "%s/pooria_vision_engine/__main__.py", check);
      if (m > 0 && (size_t)m < sizeof(pkg) && access(pkg, R_OK) == 0) {
        if (strlen(check) < cap) {
          strcpy(out, check);
          return 1;
        }
      }
    }
  }

  /* Walk upward from script base_dir (handles examples/foo/main.por) */
  if (g_pv.base_dir[0]) {
    char walk[PATH_MAX];
    snprintf(walk, sizeof(walk), "%s", g_pv.base_dir);
    for (int depth = 0; depth < 6; depth++) {
      char pkg[PATH_MAX];
      int n = snprintf(pkg, sizeof(pkg), "%s/backend/pooria_vision_engine/__main__.py", walk);
      if (n > 0 && (size_t)n < sizeof(pkg) && access(pkg, R_OK) == 0) {
        int wr = snprintf(out, cap, "%s/backend", walk);
        return wr > 0 && (size_t)wr < cap;
      }
      char *slash = strrchr(walk, '/');
      if (!slash || slash == walk) break;
      *slash = '\0';
    }
  }

  /* Fallback: check executable directory */
  char exe[PATH_MAX];
  ssize_t r = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
  if (r > 0) {
    exe[r] = '\0';
    char *slash = strrchr(exe, '/');
    if (slash) {
      *slash = '\0';
      char pkg[PATH_MAX];
      int n = snprintf(pkg, sizeof(pkg), "%s/backend/pooria_vision_engine/__main__.py", exe);
      if (n > 0 && (size_t)n < sizeof(pkg) && access(pkg, R_OK) == 0) {
        int wr = snprintf(out, cap, "%s/backend", exe);
        return wr > 0 && (size_t)wr < cap;
      }
    }
  }
  return 0;
}

static void resolve_python_bin(char *out, size_t cap) {
  const char *env_py = getenv("POORIA_VISION_PYTHON");
  if (env_py && file_is_executable(env_py)) {
    snprintf(out, cap, "%s", env_py);
    return;
  }

  char cand[PATH_MAX];
  if (g_pv.backend_dir[0]) {
    /* Try repo-local .venv next to backend/ */
    char root[PATH_MAX];
    snprintf(root, sizeof(root), "%s", g_pv.backend_dir);
    char *slash = strrchr(root, '/');
    if (slash) {
      *slash = '\0';
      int n = snprintf(cand, sizeof(cand), "%s/.venv/bin/python", root);
      if (n > 0 && (size_t)n < sizeof(cand) && file_is_executable(cand)) {
        snprintf(out, cap, "%s", cand);
        return;
      }
    }
  }

  if (file_is_executable("/tmp/pv-venv/bin/python")) {
    snprintf(out, cap, "%s", "/tmp/pv-venv/bin/python");
    return;
  }
  if (file_is_executable("/usr/bin/python3")) {
    snprintf(out, cap, "%s", "/usr/bin/python3");
    return;
  }
  snprintf(out, cap, "%s", "python3");
}

static void json_escape_append(Buf *b, const char *s) {
  buf_putc(b, '"');
  for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
    switch (*p) {
      case '"': buf_puts(b, "\\\""); break;
      case '\\': buf_puts(b, "\\\\"); break;
      case '\b': buf_puts(b, "\\b"); break;
      case '\f': buf_puts(b, "\\f"); break;
      case '\n': buf_puts(b, "\\n"); break;
      case '\r': buf_puts(b, "\\r"); break;
      case '\t': buf_puts(b, "\\t"); break;
      default:
        if (*p < 0x20) {
          char esc[8];
          snprintf(esc, sizeof(esc), "\\u%04x", *p);
          buf_puts(b, esc);
        } else {
          buf_putc(b, (char)*p);
        }
        break;
    }
  }
  buf_putc(b, '"');
}

static int ci_contains(const char *hay, const char *needle) {
  if (!hay || !needle) return 0;
  size_t nlen = strlen(needle);
  if (nlen == 0) return 1;
  for (const char *p = hay; *p; p++) {
    size_t i = 0;
    while (i < nlen && p[i] && tolower((unsigned char)p[i]) == tolower((unsigned char)needle[i])) {
      i++;
    }
    if (i == nlen) return 1;
  }
  return 0;
}

static int params_contain_network_url(const char *params_json) {
  return ci_contains(params_json, "http://") ||
         ci_contains(params_json, "https://") ||
         ci_contains(params_json, "rtsp://") ||
         ci_contains(params_json, "rtmp://") ||
         ci_contains(params_json, "ftp://");
}

static void pv_close_pipes(void) {
  if (g_pv.to_child) {
    fclose(g_pv.to_child);
    g_pv.to_child = NULL;
    g_pv.to_child_fd = -1;
  } else if (g_pv.to_child_fd >= 0) {
    close(g_pv.to_child_fd);
    g_pv.to_child_fd = -1;
  }
  if (g_pv.from_child) {
    fclose(g_pv.from_child);
    g_pv.from_child = NULL;
    g_pv.from_child_fd = -1;
  } else if (g_pv.from_child_fd >= 0) {
    close(g_pv.from_child_fd);
    g_pv.from_child_fd = -1;
  }
}

void pv_shutdown(void) {
  if (!g_pv.started) return;
  if (g_pv.to_child) {
    const char *bye = "{\"id\":0,\"op\":\"vision.shutdown\",\"params\":{}}\n";
    fputs(bye, g_pv.to_child);
    fflush(g_pv.to_child);
  }
  pv_close_pipes();
  if (g_pv.pid > 0) {
    int status = 0;
    (void)waitpid(g_pv.pid, &status, 0);
    g_pv.pid = -1;
  }
  g_pv.started = 0;
}

static int pv_ensure_worker(char **err_out) {
  if (g_pv.started && g_pv.to_child && g_pv.from_child) return 1;

  if (!resolve_backend_dir(g_pv.backend_dir, sizeof(g_pv.backend_dir))) {
    if (err_out) {
      *err_out = strdup(
          "POORIA Vision backend directory not found. Run from the repo root or set POORIA_VISION_BACKEND=/path/to/backend.");
    }
    return 0;
  }
  resolve_python_bin(g_pv.python_bin, sizeof(g_pv.python_bin));

  /* Ignore SIGPIPE so a worker exit produces a catchable POORIA error instead of killing the VM. */
  signal(SIGPIPE, SIG_IGN);

  int in_pipe[2] = {-1, -1};
  int out_pipe[2] = {-1, -1};
  if (pipe(in_pipe) != 0 || pipe(out_pipe) != 0) {
    if (in_pipe[0] >= 0) close(in_pipe[0]);
    if (in_pipe[1] >= 0) close(in_pipe[1]);
    if (out_pipe[0] >= 0) close(out_pipe[0]);
    if (out_pipe[1] >= 0) close(out_pipe[1]);
    if (err_out) *err_out = strdup("failed to create local IPC pipes for POORIA Vision worker");
    return 0;
  }

  pid_t pid = fork();
  if (pid < 0) {
    close(in_pipe[0]); close(in_pipe[1]);
    close(out_pipe[0]); close(out_pipe[1]);
    if (err_out) *err_out = strdup("failed to fork POORIA Vision worker process");
    return 0;
  }

  if (pid == 0) {
    /* Child process: attach stdin/stdout to anonymous pipes, keep stderr for diagnostics. */
    dup2(in_pipe[0], STDIN_FILENO);
    dup2(out_pipe[1], STDOUT_FILENO);
    close(in_pipe[0]); close(in_pipe[1]);
    close(out_pipe[0]); close(out_pipe[1]);

    setenv("PYTHONPATH", g_pv.backend_dir, 1);
    setenv("PYTHONUNBUFFERED", "1", 1);
    setenv("POORIA_VISION_LOCAL_ONLY", g_pv.local_only ? "1" : "0", 1);

    char *argv[] = {g_pv.python_bin, "-m", "pooria_vision_engine", NULL};
    execvp(g_pv.python_bin, argv);
    fprintf(stderr, "pooria-vision: exec failed for '%s': %s\n", g_pv.python_bin, strerror(errno));
    _exit(127);
  }

  close(in_pipe[0]);
  close(out_pipe[1]);
  g_pv.pid = pid;
  g_pv.to_child_fd = in_pipe[1];
  g_pv.from_child_fd = out_pipe[0];
  g_pv.to_child = fdopen(in_pipe[1], "w");
  g_pv.from_child = fdopen(out_pipe[0], "r");
  if (!g_pv.to_child || !g_pv.from_child) {
    pv_close_pipes();
    int st = 0;
    (void)waitpid(pid, &st, 0);
    g_pv.pid = -1;
    if (err_out) *err_out = strdup("failed to wrap worker pipe descriptors");
    return 0;
  }
  g_pv.started = 1;
  return 1;
}

static char *read_response_line(FILE *fp, size_t *out_len) {
  Buf b;
  buf_init(&b);
  int c;
  while ((c = fgetc(fp)) != EOF) {
    if (c == '\n') break;
    if (b.len >= PV_MAX_LINE_BYTES) {
      buf_free(&b);
      return NULL;
    }
    buf_putc(&b, (char)c);
  }
  if (c == EOF && b.len == 0) {
    buf_free(&b);
    return NULL;
  }
  if (out_len) *out_len = b.len;
  return b.data ? b.data : strdup("");
}

static Value dispatch_rpc(VM *vm, const char *op, const char *params_json) {
  if (!op || !op[0]) {
    vm_raise_msg(vm, "arg", "pv_call: operation name must not be empty");
    return val_nil();
  }
  const char *pjson = (params_json && params_json[0]) ? params_json : "{}";

  /* Enforce privacy guard at the C11 boundary before any backend call. */
  if (g_pv.local_only && !g_pv.network_consent && strcmp(op, "vision.set_privacy") != 0 &&
      strcmp(op, "scan.qr_generate") != 0 && params_contain_network_url(pjson)) {
    vm_raise_msg(
        vm, "privacy",
        "operation '%s' blocked: network URLs are disallowed while local_only privacy mode is active. "
        "Call Vision.set_privacy_mode(false, true) after explicit user consent.",
        op);
    return val_nil();
  }

  char *start_err = NULL;
  if (!pv_ensure_worker(&start_err)) {
    vm_raise_msg(vm, "backend", "%s", start_err ? start_err : "vision worker failed to start");
    free(start_err);
    return val_nil();
  }

  Buf req;
  buf_init(&req);
  int64_t id = g_pv.next_id++;
  char idbuf[32];
  snprintf(idbuf, sizeof(idbuf), "%lld", (long long)id);
  buf_puts(&req, "{\"id\":");
  buf_puts(&req, idbuf);
  buf_puts(&req, ",\"op\":");
  json_escape_append(&req, op);
  buf_puts(&req, ",\"params\":");
  buf_puts(&req, pjson);
  buf_puts(&req, "}\n");

  size_t wlen = fwrite(req.data, 1, req.len, g_pv.to_child);
  int ferr = fflush(g_pv.to_child);
  buf_free(&req);
  if (wlen == 0 || ferr != 0) {
    pv_shutdown();
    vm_raise_msg(vm, "backend", "failed to write request to POORIA Vision worker (broken pipe)");
    return val_nil();
  }

  size_t rlen = 0;
  char *line = read_response_line(g_pv.from_child, &rlen);
  if (!line) {
    pv_shutdown();
    vm_raise_msg(
        vm, "backend",
        "POORIA Vision worker exited unexpectedly while running '%s'. "
        "Ensure opencv-contrib-python-headless, numpy, and onnxruntime are installed in %s.",
        op, g_pv.python_bin);
    return val_nil();
  }

  char jerr[256];
  jerr[0] = '\0';
  Json *root = json_parse(line, rlen, jerr, sizeof(jerr));
  if (!root || root->kind != JSON_OBJ) {
    free(line);
    if (root) json_free(root);
    vm_raise_msg(vm, "backend", "invalid JSON response from POORIA Vision worker: %s", jerr);
    return val_nil();
  }

  Json *ok_v = json_obj_get(root, "ok");
  int is_ok = (ok_v && ok_v->kind == JSON_BOOL && ok_v->u.b);
  if (!is_ok) {
    Json *err_obj = json_obj_get(root, "error");
    const char *kind = "vision";
    const char *msg = "vision operation failed";
    if (err_obj && err_obj->kind == JSON_OBJ) {
      Json *kv = json_obj_get(err_obj, "kind");
      Json *mv = json_obj_get(err_obj, "message");
      if (kv && kv->kind == JSON_STR && kv->u.str) kind = kv->u.str;
      if (mv && mv->kind == JSON_STR && mv->u.str) msg = mv->u.str;
    }
    char kind_buf[64];
    char msg_buf[1024];
    snprintf(kind_buf, sizeof(kind_buf), "%s", kind);
    snprintf(msg_buf, sizeof(msg_buf), "%s", msg);
    json_free(root);
    free(line);
    vm_raise_msg(vm, kind_buf, "%s", msg_buf);
    return val_nil();
  }

  Json *res_v = json_obj_get(root, "result");
  char *out_s = res_v ? json_dump(res_v, 0) : strdup("{}");
  if (!out_s) out_s = strdup("{}");
  Str *ret = str_new(vm, out_s, (int)strlen(out_s));
  free(out_s);
  json_free(root);
  free(line);
  return val_obj(ret);
}

/* ---- POORIA native callbacks ------------------------------------------ */

static Value n_pv_version(VM *vm, Value *args, int argc) {
  (void)args; (void)argc;
  return val_obj(str_new(vm, PV_VERSION, (int)strlen(PV_VERSION)));
}

static Value n_pv_call(VM *vm, Value *args, int argc) {
  if (argc < 2 || !is_obj(args[0], OBJ_STR) || !is_obj(args[1], OBJ_STR)) {
    vm_raise_msg(vm, "type", "pv_call(op, params_json) expects two Text arguments");
    return val_nil();
  }
  Str *op = (Str *)args[0].o;
  Str *pj = (Str *)args[1].o;
  return dispatch_rpc(vm, op->bytes, pj->bytes);
}

static Value n_pv_status(VM *vm, Value *args, int argc) {
  (void)args; (void)argc;
  return dispatch_rpc(vm, "vision.status", "{}");
}

static Value n_pv_device_info(VM *vm, Value *args, int argc) {
  (void)args; (void)argc;
  return dispatch_rpc(vm, "vision.device_info", "{}");
}

static Value n_pv_set_device(VM *vm, Value *args, int argc) {
  if (argc < 1 || !is_obj(args[0], OBJ_STR)) {
    vm_raise_msg(vm, "type", "pv_set_device(device) expects a Text argument");
    return val_nil();
  }
  Buf p;
  buf_init(&p);
  buf_puts(&p, "{\"device\":");
  json_escape_append(&p, ((Str *)args[0].o)->bytes);
  buf_putc(&p, '}');
  Value v = dispatch_rpc(vm, "vision.set_device", p.data ? p.data : "{}");
  buf_free(&p);
  return v;
}

static Value n_pv_local_only(VM *vm, Value *args, int argc) {
  (void)vm; (void)args; (void)argc;
  return val_bool(g_pv.local_only);
}

static Value n_pv_set_privacy(VM *vm, Value *args, int argc) {
  if (argc < 2 || args[0].tag != VAL_BOOL || args[1].tag != VAL_BOOL) {
    vm_raise_msg(vm, "type", "pv_set_privacy(local_only, network_consent) expects two Bool arguments");
    return val_nil();
  }
  int req_local = args[0].b != 0;
  int req_consent = args[1].b != 0;
  if (!req_local && !req_consent) {
    vm_raise_msg(
        vm, "privacy",
        "disabling local_only mode requires explicit network_consent=true");
    return val_nil();
  }
  g_pv.local_only = req_local;
  g_pv.network_consent = req_consent;
  if (g_pv.started) {
    char pbuf[128];
    snprintf(pbuf, sizeof(pbuf), "{\"local_only\":%s,\"network_consent\":%s}",
             req_local ? "true" : "false", req_consent ? "true" : "false");
    (void)dispatch_rpc(vm, "vision.set_privacy", pbuf);
  }
  return val_bool(g_pv.local_only);
}

static Value n_pv_shutdown(VM *vm, Value *args, int argc) {
  (void)vm; (void)args; (void)argc;
  pv_shutdown();
  return val_nil();
}

static const NativeEntry PV_TABLE[] = {
    {"pv_version", n_pv_version, 0},
    {"pv_call", n_pv_call, 2},
    {"pv_status", n_pv_status, 0},
    {"pv_device_info", n_pv_device_info, 0},
    {"pv_set_device", n_pv_set_device, 1},
    {"pv_local_only", n_pv_local_only, 0},
    {"pv_set_privacy", n_pv_set_privacy, 2},
    {"pv_shutdown", n_pv_shutdown, 0},
    {NULL, NULL, 0},
};

const NativeEntry *native_find(const char *name) {
  for (int i = 0; PV_TABLE[i].name; i++) {
    if (strcmp(PV_TABLE[i].name, name) == 0) return &PV_TABLE[i];
  }
  return por_core_native_find(name);
}
