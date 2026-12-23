/* pooria-vision: command-line runner embedding the POORIA language VM and Vision natives. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "fs.h"
#include "pv_bridge.h"

int por_cli_main(int argc, char **argv);

int main(int argc, char **argv) {
  if (argc >= 3 && (strcmp(argv[1], "run") == 0 || strcmp(argv[1], "check") == 0 || strcmp(argv[1], "build") == 0)) {
    char *dir = fs_dirname(argv[2]);
    if (dir) {
      pv_set_base_dir(dir);
      free(dir);
    }
  } else {
    pv_set_base_dir(".");
  }
  int rc = por_cli_main(argc, argv);
  pv_shutdown();
  return rc;
}
