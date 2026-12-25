# make check: full local CI for Rust workspace, C11/C++17 ABI header, primitives,
# all 4 `lmf new` templates (C, C++, Rust, Zig), Python testkit, selftest, and hygiene gates.
RUFF ?= uvx ruff@0.17.6
CC ?= cc
CXX ?= c++
ZIG ?= zig
ABI_WARN_FLAGS := -Wall -Wextra -Werror -Wpedantic -Wpadded
PRIMITIVES_INC := -Iinclude -Iprimitives/common -Iprimitives/cuda -Iprimitives/hip -Iprimitives/metal
PRIMITIVES_HEADERS := $(sort $(wildcard primitives/common/*.h primitives/cuda/*.h primitives/hip/*.h primitives/metal/*.h))
MAX_LINES := 600
SHELL_SCRIPTS := $(wildcard scripts/*.sh)
TESTKIT_PYTHONPATH := testkit/src
LMF_BIN := ./target/debug/lmf

.PHONY: check rust-check rust-fmt rust-clippy rust-test abi-check primitives-check templates-check py-lint py-test selftest scrub shell names lines whitespace

check: rust-check abi-check primitives-check templates-check py-lint py-test selftest scrub shell names lines whitespace

rust-check: rust-fmt rust-clippy rust-test

rust-fmt:
	cargo fmt --all -- --check

rust-clippy:
	cargo clippy --workspace --all-targets -- -D warnings

rust-test:
	cargo test --workspace

abi-check:
	@mkdir -p target/abi-check
	printf '#include "lmframe_core.h"\nint main(void) { return (int)LMF_ABI_VERSION; }\n' \
		| $(CC) -std=c11 $(ABI_WARN_FLAGS) -Iinclude -x c - -fsyntax-only
	printf '#include "lmframe_core.h"\nint main() { return static_cast<int>(LMF_ABI_VERSION); }\n' \
		| $(CXX) -std=c++17 $(ABI_WARN_FLAGS) -Iinclude -x c++ - -fsyntax-only

primitives-check:
	@mkdir -p target/primitives-check
	@set -e; for hdr in $(PRIMITIVES_HEADERS); do \
		printf '#include "%s"\nint main(void) { return 0; }\n' "$$hdr" \
			| $(CC) -std=c11 $(ABI_WARN_FLAGS) -I. $(PRIMITIVES_INC) -x c - -fsyntax-only; \
		printf '#include "%s"\nint main() { return 0; }\n' "$$hdr" \
			| $(CXX) -std=c++17 $(ABI_WARN_FLAGS) -I. $(PRIMITIVES_INC) -x c++ - -fsyntax-only; \
	done
	$(CC) -std=c11 $(ABI_WARN_FLAGS) -fPIC $(PRIMITIVES_INC) -c \
		primitives/cuda/lmf_cuda_loader.c -o target/primitives-check/lmf_cuda_loader.o
	$(CC) -std=c11 $(ABI_WARN_FLAGS) $(PRIMITIVES_INC) \
		primitives/tests/test_common.c -o target/primitives-check/test_common
	$(CC) -std=c11 $(ABI_WARN_FLAGS) $(PRIMITIVES_INC) \
		primitives/tests/test_phase_timer_disabled.c -o target/primitives-check/test_phase_timer_disabled
	$(CC) -std=c11 $(ABI_WARN_FLAGS) $(PRIMITIVES_INC) \
		primitives/tests/test_backends.c target/primitives-check/lmf_cuda_loader.o -ldl \
		-o target/primitives-check/test_backends
	$(CXX) -std=c++17 $(ABI_WARN_FLAGS) $(PRIMITIVES_INC) \
		primitives/tests/test_cxx17.cpp target/primitives-check/lmf_cuda_loader.o -ldl \
		-o target/primitives-check/test_cxx17
	./target/primitives-check/test_common
	./target/primitives-check/test_phase_timer_disabled
	./target/primitives-check/test_backends
	./target/primitives-check/test_cxx17

templates-check:
	cargo build --bin lmf
	rm -rf target/templates-check
	@mkdir -p target/templates-check
	$(LMF_BIN) new c-core --lang c --backend cpu --dir target/templates-check/c-core
	$(MAKE) -C target/templates-check/c-core CC="$(CC)"
	$(LMF_BIN) check-abi --manifest target/templates-check/c-core/lmframe.toml
	$(MAKE) -C target/templates-check/c-core clean
	$(MAKE) -C target/templates-check/c-core CC="$(CC)" BACKEND=cuda
	$(LMF_BIN) check-abi --manifest target/templates-check/c-core/lmframe.toml
	$(LMF_BIN) new cpp-core --lang cpp --backend cuda --dir target/templates-check/cpp-core
	$(MAKE) -C target/templates-check/cpp-core CXX="$(CXX)"
	$(LMF_BIN) check-abi --manifest target/templates-check/cpp-core/lmframe.toml
	$(MAKE) -C target/templates-check/cpp-core clean
	$(MAKE) -C target/templates-check/cpp-core CXX="$(CXX)" BACKEND=hip
	$(LMF_BIN) check-abi --manifest target/templates-check/cpp-core/lmframe.toml
	$(MAKE) -C target/templates-check/cpp-core clean
	$(MAKE) -C target/templates-check/cpp-core CXX="$(CXX)" BACKEND=metal
	$(LMF_BIN) check-abi --manifest target/templates-check/cpp-core/lmframe.toml
	$(LMF_BIN) new rust-core --lang rust --dir target/templates-check/rust-core
	cargo build --manifest-path target/templates-check/rust-core/Cargo.toml
	$(LMF_BIN) check-abi --manifest target/templates-check/rust-core/lmframe.toml
	$(LMF_BIN) new zig-core --lang zig --dir target/templates-check/zig-core
	cd target/templates-check/zig-core && $(ZIG) build
	$(LMF_BIN) check-abi --manifest target/templates-check/zig-core/lmframe.toml

py-lint:
	$(RUFF) check testkit scripts
	$(RUFF) format --check testkit scripts

py-test:
	PYTHONPATH=$(TESTKIT_PYTHONPATH) pytest -q testkit/tests

selftest:
	PYTHONPATH=$(TESTKIT_PYTHONPATH) python3 -m recipe_testkit selftest

scrub:
	PYTHONPATH=$(TESTKIT_PYTHONPATH) python3 -m recipe_testkit publish-check .

shell:
	@if [ -n "$(SHELL_SCRIPTS)" ]; then shellcheck $(SHELL_SCRIPTS); fi

names:
	python3 scripts/real_names.py

lines:
	python3 scripts/max_lines.py $(MAX_LINES)

whitespace:
	@if git rev-parse --verify -q HEAD >/dev/null 2>&1; then \
		git diff --check HEAD -- .; \
		git diff --check --cached -- .; \
	fi
