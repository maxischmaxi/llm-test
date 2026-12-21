# ---------------------------------------------------------------------------
# usage:
#   make                   debug build (default)
#   make BUILD=release     optimized build, use it for training
#   make run ARGS="..."    build and run with arguments
#   make test              run all tests
#   make DEFINES="-define:TRAIN_STEPS=2000"
#                          override hyperparameters at compile time
#   make help              list all targets
# ---------------------------------------------------------------------------

BIN      ?= $(notdir $(CURDIR))
BUILD    ?= debug
ODIN     ?= odin
SANITIZE ?= 1
DEFINES  ?=

SRC_DIR   := src
TEST_DIR  := tests
BUILD_DIR := build
OUT_DIR   := $(BUILD_DIR)/$(BUILD)
TARGET    := $(OUT_DIR)/$(BIN)

# --- flags -----------------------------------------------------------------

# -vet: unused variables/imports, shadowing, ...
# -strict-style: trailing commas, no unneeded semicolons, ...
CHECKS := -vet -strict-style -vet-cast -vet-tabs -warnings-as-errors

ifeq ($(BUILD),debug)
  FLAGS := -debug -o:none
  ifeq ($(SANITIZE),1)
    FLAGS += -sanitize:address
  endif
else ifeq ($(BUILD),release)
  FLAGS := -o:speed
else
  $(error unknown BUILD '$(BUILD)', expected 'debug' or 'release')
endif

FLAGS += $(CHECKS) $(DEFINES)


# --- targets ---------------------------------------------------------------

.DEFAULT_GOAL := all
.PHONY: all release run test check format clean help

all: $(TARGET) ## build (default, BUILD=debug)

release: ## shortcut for make BUILD=release
	@$(MAKE) --no-print-directory BUILD=release

run: $(TARGET) ## build and run, pass arguments with ARGS="..."
	@./$(TARGET) $(ARGS)

test: ## build and run all tests
	@mkdir -p $(OUT_DIR)
	$(ODIN) test $(TEST_DIR) -out:$(OUT_DIR)/tests $(FLAGS)

check: ## type check without building
	$(ODIN) check $(SRC_DIR) $(CHECKS)
	$(ODIN) check $(TEST_DIR) -no-entry-point $(CHECKS)

# odinfmt is part of ols, it reads odinfmt.json
format: ## format all sources with odinfmt
	odinfmt -w $(SRC_DIR)
	odinfmt -w $(TEST_DIR)

# always rebuilt: odin compiles the whole package in about a second anyway,
# and a changed DEFINES would otherwise be ignored
$(TARGET): FORCE
	@mkdir -p $(dir $@)
	$(ODIN) build $(SRC_DIR) -out:$@ $(FLAGS)

FORCE:

clean: ## remove build output
	rm -rf $(BUILD_DIR)

help: ## show this help
	@grep -hE '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) | \
	  awk 'BEGIN { FS = ":.*## " } { printf "  %-14s %s\n", $$1, $$2 }'
