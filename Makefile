# make check: full local CI for Rust workspace, C11/C++17 ABI header, primitives,
# all 4 `subframe new` templates (C, C++, Rust, Zig), Python testkit, selftest, and hygiene gates.
RUFF ?= uvx ruff@0.17.6
PYTEST ?= $(shell command -v pytest >/dev/null 2>&1 && echo pytest || echo "uvx pytest")
CC ?= cc
CXX ?= c++
ZIG ?= zig
GO ?= go
GOLANGCI_LINT ?= $(GO) run github.com/golangci/golangci-lint/v2/cmd/golangci-lint@v2.15.0
WEB_BIN := bin/server
PLATFORM_FILE ?= platform.yaml
DEPLOY_SETUP := cd deploy && $(GO) build -o ../bin/railway-setup ./cmd/railway-setup && ../bin/railway-setup
ABI_WARN_FLAGS := -Wall -Wextra -Werror -Wpedantic -Wpadded
PRIMITIVES_INC := -Iinclude -Iprimitives/common -Iprimitives/cuda -Iprimitives/hip -Iprimitives/metal
PRIMITIVES_HEADERS := $(sort $(wildcard primitives/common/*.h primitives/cuda/*.h primitives/hip/*.h primitives/metal/*.h))
MAX_LINES := 600
SHELL_SCRIPTS := $(wildcard scripts/*.sh)
TESTKIT_PYTHONPATH := testkit/src
SUBFRAME_BIN := ./target/debug/subframe
SUBFRAME_ABS := $(CURDIR)/target/debug/subframe
EXAMPLE_DIRS := $(sort $(patsubst %/Makefile,%,$(wildcard examples/*/Makefile)))
# make ci-local's statements reach it unexpanded and as single arguments:
# taken raw ($(value)), exported, and quoted by the shell, so a $, a quote
# or a newline in RAN stays what you typed.
override RAN := $(value RAN)
override FAILED := $(value FAILED)
override COMMIT := $(value COMMIT)
export RAN FAILED COMMIT
UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
LIB_EXT := dylib
else
LIB_EXT := so
endif

.PHONY: check ci-local secret-scan rust-check rust-fmt rust-clippy rust-test abi-check primitives-check templates-check examples-check web-generate web-build web-test web-lint web-dev web-check deploy-check railway-doctor railway-plan railway-apply railway-setup railway-up railway-verify py-lint py-test selftest scrub publish-check-history shell names lines whitespace

check: rust-check abi-check primitives-check templates-check examples-check web-check py-lint py-test selftest scrub shell names lines whitespace

ci-local:
	$(GO) run ./scripts/cilocal run $${RAN:+--ran "$$RAN"} $${FAILED:+--failed "$$FAILED"} $${COMMIT:+--commit "$$COMMIT"}

secret-scan:
	$(GO) run ./scripts/cilocal secret-scan $(if $(ARGS),$(ARGS),--base $$(git merge-base HEAD origin/main))

rust-check: rust-fmt rust-clippy rust-test

rust-fmt:
	cargo fmt --all -- --check

rust-clippy:
	cargo clippy --workspace --all-targets -- -D warnings

rust-test:
	cargo test --workspace

abi-check:
	@mkdir -p target/abi-check
	printf '#include "subframe_core.h"\nint main(void) { return (int)SF_ABI_VERSION; }\n' \
		| $(CC) -std=c11 $(ABI_WARN_FLAGS) -Iinclude -x c - -fsyntax-only
	printf '#include "subframe_core.h"\nint main() { return static_cast<int>(SF_ABI_VERSION); }\n' \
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
		primitives/cuda/sf_cuda_loader.c -o target/primitives-check/sf_cuda_loader.o
	$(CC) -std=c11 $(ABI_WARN_FLAGS) $(PRIMITIVES_INC) \
		primitives/tests/test_common.c -o target/primitives-check/test_common
	$(CC) -std=c11 $(ABI_WARN_FLAGS) $(PRIMITIVES_INC) \
		primitives/tests/test_phase_timer_disabled.c -o target/primitives-check/test_phase_timer_disabled
	$(CC) -std=c11 $(ABI_WARN_FLAGS) $(PRIMITIVES_INC) \
		primitives/tests/test_backends.c target/primitives-check/sf_cuda_loader.o -ldl \
		-o target/primitives-check/test_backends
	$(CXX) -std=c++17 $(ABI_WARN_FLAGS) $(PRIMITIVES_INC) \
		primitives/tests/test_cxx17.cpp target/primitives-check/sf_cuda_loader.o -ldl \
		-o target/primitives-check/test_cxx17
	./target/primitives-check/test_common
	./target/primitives-check/test_phase_timer_disabled
	./target/primitives-check/test_backends
	./target/primitives-check/test_cxx17

templates-check:
	cargo build --bin subframe
	rm -rf target/templates-check
	@mkdir -p target/templates-check
	$(SUBFRAME_BIN) new c-core --lang c --backend cpu --dir target/templates-check/c-core
	$(MAKE) -C target/templates-check/c-core CC="$(CC)"
	cd target/templates-check/c-core && $(SUBFRAME_ABS) check-abi
	if (cd target/templates-check/c-core && $(SUBFRAME_ABS) kl-eval --tokens 4 --allow-self-reference >/dev/null 2>&1); then echo "expected kl-eval to reject core without SF_CORE_CAP_LOGITS_TOPK"; exit 1; fi
	$(MAKE) -C target/templates-check/c-core clean
	$(MAKE) -C target/templates-check/c-core CC="$(CC)" BACKEND=cuda
	cd target/templates-check/c-core && $(SUBFRAME_ABS) check-abi
	$(SUBFRAME_BIN) new cpp-core --lang cpp --backend cuda --dir target/templates-check/cpp-core
	$(MAKE) -C target/templates-check/cpp-core CXX="$(CXX)"
	cd target/templates-check/cpp-core && $(SUBFRAME_ABS) check-abi
	$(MAKE) -C target/templates-check/cpp-core clean
	$(MAKE) -C target/templates-check/cpp-core CXX="$(CXX)" BACKEND=hip
	cd target/templates-check/cpp-core && $(SUBFRAME_ABS) check-abi
	$(MAKE) -C target/templates-check/cpp-core clean
	$(MAKE) -C target/templates-check/cpp-core CXX="$(CXX)" BACKEND=metal
	cd target/templates-check/cpp-core && $(SUBFRAME_ABS) check-abi
	$(SUBFRAME_BIN) new rust-core --backend cuda --dir target/templates-check/rust-core
	cargo build --manifest-path target/templates-check/rust-core/Cargo.toml
	cd target/templates-check/rust-core && $(SUBFRAME_ABS) check-abi
	$(SUBFRAME_BIN) new zig-core --lang zig --backend metal --dir target/templates-check/zig-core
	cd target/templates-check/zig-core && $(ZIG) build
	cd target/templates-check/zig-core && $(SUBFRAME_ABS) check-abi

examples-check:
	cargo build --bin subframe
	@set -e; for dir in $(EXAMPLE_DIRS); do \
		$(MAKE) -C "$$dir" clean; \
		$(MAKE) -C "$$dir" CC="$(CC)" ZIG="$(ZIG)" BACKEND=cpu; \
		$(MAKE) -C "$$dir" CC="$(CC)" ZIG="$(ZIG)" BACKEND=cpu test; \
		lib="$$(awk -F'"' '/library/ {print $$2; exit}' "$$dir/subframe.toml" | sed -E 's/\.(so|dylib)$$/.$(LIB_EXT)/')"; \
		(cd "$$dir" && $(SUBFRAME_ABS) check-abi --core "$$lib" && $(SUBFRAME_ABS) kl-eval --core "$$lib" --mode decode --tokens 8 --ref-core "$$lib" --allow-self-reference >/dev/null); \
		$(MAKE) -C "$$dir" clean; \
	done

web-generate:
	$(GO) generate ./apps/web/...
	$(GO) tool templ generate -path packages/uikit
	$(GO) tool templ generate -path apps/web/ui

web-build:
	CGO_ENABLED=0 $(GO) build -trimpath -ldflags='-s -w' -o $(WEB_BIN) ./apps/web/cmd/server

web-test:
	$(GO) test -race ./...

web-lint:
	@test -z "$$(gofmt -l apps packages scripts)" || (gofmt -l apps packages scripts && echo 'gofmt: run gofmt -w apps packages scripts' && exit 1)
	$(GOLANGCI_LINT) run ./...
	$(GO) run ./scripts/namelint ./...
	./scripts/check-test-boundaries.sh
	./scripts/check-ui-api-paths.sh

web-dev:
	$(GO) run ./apps/web/cmd/server serve

web-check: web-lint web-test web-build deploy-check

deploy-check:
	@test -z "$$(gofmt -l deploy)" || (gofmt -l deploy && echo 'gofmt: run gofmt -w deploy' && exit 1)
	$(GO) build -o bin/namelint ./scripts/namelint
	cd deploy && $(GO) vet ./... && (cd .railway && $(GO) vet railway.go) && $(GO) test -race ./... && $(GOLANGCI_LINT) run -c ../.golangci.yml ./... && ../bin/namelint ./...

railway-doctor:
	@$(DEPLOY_SETUP) doctor -config $(PLATFORM_FILE) $(ARGS)

railway-plan:
	@$(DEPLOY_SETUP) plan -config $(PLATFORM_FILE) $(ARGS)

railway-apply:
	@$(DEPLOY_SETUP) apply -config $(PLATFORM_FILE) $(if $(filter 1,$(CONFIRM_DESTRUCTIVE)),-confirm-destructive) $(ARGS)

railway-setup: railway-apply

railway-up:
	@$(DEPLOY_SETUP) up -config $(PLATFORM_FILE) $(if $(PLATFORM_ENV),-env $(PLATFORM_ENV)) $(ARGS)

railway-verify:
	@$(DEPLOY_SETUP) verify -config $(PLATFORM_FILE) $(if $(PLATFORM_ENV),-env $(PLATFORM_ENV)) $(ARGS)

py-lint:
	$(RUFF) check testkit scripts
	$(RUFF) format --check testkit scripts

py-test:
	PYTHONPATH=$(TESTKIT_PYTHONPATH) $(PYTEST) -q testkit/tests

selftest:
	PYTHONPATH=$(TESTKIT_PYTHONPATH) python3 -m recipe_testkit selftest

scrub:
	PYTHONPATH=$(TESTKIT_PYTHONPATH) python3 -m recipe_testkit publish-check .

publish-check-history:
	@revs="$(REVS)"; \
	if [ -z "$$revs" ]; then \
		if git rev-parse --verify -q origin/dev >/dev/null 2>&1; then revs="origin/dev..HEAD"; \
		elif git rev-parse --verify -q origin/main >/dev/null 2>&1; then revs="origin/main..HEAD"; \
		else revs="HEAD"; fi; \
	fi; \
	if [ "$$revs" = "--all" ]; then \
		PYTHONPATH=$(TESTKIT_PYTHONPATH) python3 -m recipe_testkit publish-check --history .; \
	else \
		PYTHONPATH=$(TESTKIT_PYTHONPATH) python3 -m recipe_testkit publish-check --history --revs "$$revs" .; \
	fi

shell:
	@if [ -n "$(SHELL_SCRIPTS)" ]; then shellcheck $(SHELL_SCRIPTS); fi

names:
	python3 scripts/real_names.py --selftest
	python3 scripts/real_names.py

lines:
	python3 scripts/max_lines.py $(MAX_LINES)

whitespace:
	@if git rev-parse --verify -q HEAD >/dev/null 2>&1; then \
		git diff --check HEAD -- .; \
		git diff --check --cached -- .; \
	fi
