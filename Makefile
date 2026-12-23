# POORIA Vision build
# Builds the native `pooria-vision` executable linking the pinned unmodified
# upstream `pooria-language` compiler/VM with `runtime/pv_bridge.c` and the
# embedded POORIA Vision modules (`modules/*.por`).

CC       ?= gcc
PYTHON   ?= python3
POR_DIR  ?= third_party/pooria-language
GEN_DIR  := build/gen
OBJ_DIR  := build/obj
VERSION  := $(shell cat VERSION)

CFLAGS   ?= -std=c11 -Wall -Wextra -O2 -g
LDFLAGS  ?= -lm

EXEEXT :=
IS_WINDOWS := $(filter Windows_NT,$(OS))
ifneq (,$(IS_WINDOWS)$(findstring _NT,$(shell uname -s 2>/dev/null)))
EXEEXT := .exe
LDFLAGS += -Wl,--stack,33554432 -lws2_32
endif

POR_CORE_NAMES := common source lexer type parser sema codegen lower bc \
                  format verify value gc vm compile disasm \
                  cmd_test fmt net binio repl fs sha256 json semver manifest \
                  lockfile zip http registry resolver pkgman publish cmd_pkg

POR_CORE_OBJ := $(addprefix $(OBJ_DIR)/por_,$(addsuffix .o,$(POR_CORE_NAMES)))
POR_SPECIAL_OBJ := $(OBJ_DIR)/por_natives.o $(OBJ_DIR)/por_cli.o $(OBJ_DIR)/por_stdlib_gen.o
PV_OBJ := $(OBJ_DIR)/pv_bridge.o $(OBJ_DIR)/pv_main.o

TARGET := pooria-vision$(EXEEXT)

.PHONY: all fetch clean test test-backend test-pooria bench

all: $(TARGET)

fetch:
	$(PYTHON) scripts/fetch-pooria.py --dest $(POR_DIR)

FETCH_STAMP := $(POR_DIR)/.fetched_stamp

$(FETCH_STAMP):
	$(PYTHON) scripts/fetch-pooria.py --dest $(POR_DIR)
	@touch $(FETCH_STAMP)

$(GEN_DIR)/stdlib_gen.c: $(FETCH_STAMP) modules/*.por
	@mkdir -p $(GEN_DIR)/lib
	@rm -f $(GEN_DIR)/lib/*.por
	cp $(POR_DIR)/lib/*.por modules/*.por $(GEN_DIR)/lib/
	$(PYTHON) $(POR_DIR)/tools/embed.py $(GEN_DIR)/lib $(GEN_DIR)/stdlib_gen.c

$(OBJ_DIR)/por_%.o: $(FETCH_STAMP)
	@mkdir -p $(OBJ_DIR)
	$(CC) $(CFLAGS) -w -I$(POR_DIR)/src -c $(POR_DIR)/src/$*.c -o $@

$(OBJ_DIR)/por_natives.o: $(FETCH_STAMP)
	@mkdir -p $(OBJ_DIR)
	$(CC) $(CFLAGS) -w -I$(POR_DIR)/src -Dnative_find=por_core_native_find -c $(POR_DIR)/src/natives.c -o $@

$(OBJ_DIR)/por_cli.o: $(FETCH_STAMP)
	@mkdir -p $(OBJ_DIR)
	$(CC) $(CFLAGS) -w -I$(POR_DIR)/src -Dmain=por_cli_main -c $(POR_DIR)/src/cli.c -o $@

$(OBJ_DIR)/por_stdlib_gen.o: $(GEN_DIR)/stdlib_gen.c
	@mkdir -p $(OBJ_DIR)
	$(CC) $(CFLAGS) -w -I$(POR_DIR)/src -c $< -o $@

$(OBJ_DIR)/pv_bridge.o: runtime/pv_bridge.c runtime/pv_bridge.h runtime/pv_backend.h $(FETCH_STAMP)
	@mkdir -p $(OBJ_DIR)
	$(CC) $(CFLAGS) -I$(POR_DIR)/src -Iruntime -DPV_VERSION=\"$(VERSION)\" -c $< -o $@

$(OBJ_DIR)/pv_main.o: cli/main.c runtime/pv_bridge.h $(FETCH_STAMP)
	@mkdir -p $(OBJ_DIR)
	$(CC) $(CFLAGS) -I$(POR_DIR)/src -Iruntime -DPV_VERSION=\"$(VERSION)\" -c $< -o $@

$(TARGET): $(POR_CORE_OBJ) $(POR_SPECIAL_OBJ) $(PV_OBJ)
	$(CC) $(CFLAGS) -o $@ $(POR_CORE_OBJ) $(POR_SPECIAL_OBJ) $(PV_OBJ) $(LDFLAGS)

test: all
	bash tests/run_all.sh

test-backend:
	$(PYTHON) -m unittest discover -s tests -p "test_*.py" -v

test-pooria: all
	bash tests/run_all.sh --pooria-only

bench: all
	$(PYTHON) scripts/run-benchmarks.py

clean:
	rm -rf build $(TARGET)
