#ifndef PV_BRIDGE_H
#define PV_BRIDGE_H

#include "vm.h"

#ifdef __cplusplus
extern "C" {
#endif

#ifndef PV_VERSION
#define PV_VERSION "0.1.0"
#endif

/* Set the directory of the executing script/project so backend/ is discoverable. */
void pv_set_base_dir(const char *dir);

/* Release worker subprocess and free native bridge resources. Safe to call multiple times. */
void pv_shutdown(void);

/* Override of pooria-language's native_find(); delegates core natives to por_core_native_find(). */
const NativeEntry *native_find(const char *name);

#ifdef __cplusplus
}
#endif

#endif /* PV_BRIDGE_H */
