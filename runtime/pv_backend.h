#ifndef PV_BACKEND_H
#define PV_BACKEND_H
/* POORIA Vision native backend vtable.
 *
 * The default shipped backend communicates over local anonymous pipes with the
 * persistent OpenCV + ONNX Runtime worker (`backend/pooria_vision_engine`).
 * Integrators targeting embedded/mobile/console builds can link a direct C/C++
 * backend (libopencv + libonnxruntime) implementing this vtable without
 * changing any POORIA module source code.
 */

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct PvBackend PvBackend;

typedef struct {
  int ok;                /* 1 on success, 0 on failure */
  char *result_json;     /* malloc'd JSON payload on success (caller frees) */
  char *error_kind;      /* malloc'd POORIA error kind on failure */
  char *error_message;   /* malloc'd diagnostic message on failure */
} PvResponse;

struct PvBackend {
  const char *name;
  int (*start)(PvBackend *self, char **err_out);
  PvResponse (*call)(PvBackend *self, const char *op, const char *params_json);
  void (*stop)(PvBackend *self);
  void *userdata;
};

#ifdef __cplusplus
}
#endif

#endif /* PV_BACKEND_H */
