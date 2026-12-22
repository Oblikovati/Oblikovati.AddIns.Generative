# Build the oblikovati-generative add-in as a c-shared library (.so/.dll/.dylib)
# and browser WebAssembly (js-wasm) module, and run all verification gates.
export GOTOOLCHAIN := go1.27.0
export CGO_ENABLED := 1

OS := $(shell go env GOOS)
EXT := so
ifeq ($(OS),windows)
	EXT := dll
endif
ifeq ($(OS),darwin)
	EXT := dylib
endif

LIB := oblikovati-generative.$(EXT)
WASM := oblikovati-generative.wasm
OUT ?= build
ADDINS_DIR ?= ../Oblikovati/head/addins
HDR := include/oblikovati_addin.h
LAVAPIPE_ICD ?= /usr/share/vulkan/icd.d/lvp_icd.json

include .github/ci-packages.env

.PHONY: sync-header build build-wasm install test test-race test-gpu shaders clean
.PHONY: ci-local ci-spdx ci-lint ci-test ci-race ci-gpu ci-build

sync-header: $(HDR) ## Vendor the C ABI header from oblikovati.org/api
$(HDR):
	@mkdir -p include
	@api_dir=$$(go list -m -f '{{.Dir}}' oblikovati.org/api) && \
		cp "$$api_dir/include/oblikovati_addin.h" "$(HDR)" && \
		echo "synced $(HDR) <- $$api_dir/include"

build: sync-header shaders ## Build the native c-shared add-in into $(OUT)/
	mkdir -p $(OUT)
	go build -buildmode=c-shared -o $(OUT)/$(LIB) .

build-wasm: ## Build the browser WebAssembly (js-wasm) add-in into $(OUT)/
	mkdir -p $(OUT)
	GOOS=js GOARCH=wasm CGO_ENABLED=0 go build -o $(OUT)/$(WASM) .

install: build ## Build and install the add-in into $(ADDINS_DIR)
	mkdir -p $(ADDINS_DIR)
	cp $(OUT)/$(LIB) $(ADDINS_DIR)/
	cp manifest.json $(ADDINS_DIR)/
	cp icon.svg $(ADDINS_DIR)/
	@echo "installed $(LIB) -> $(ADDINS_DIR)"

test: sync-header ## Run all cgo-free unit and license-boundary tests (CGO_ENABLED=0)
	CGO_ENABLED=0 go test -count=1 $(CI_PKGS)

test-race: sync-header ## Run race detector across pure-Go packages
	CGO_ENABLED=1 go test -race -count=1 -timeout 20m $(CI_RACE_PKGS)

test-gpu: sync-header shaders ## Run Vulkan compute tests against the active local GPU
	@if [ -n "$(CI_GPU_PKGS)" ]; then \
		CGO_ENABLED=1 go test -count=1 $(CI_GPU_PKGS); \
	else \
		echo "test-gpu: no GPU packages enabled yet (M2-F06)"; \
	fi

shaders: ## Compile gpu/shaders/*.comp to Vulkan 1.3 SPIR-V (no-op if glslangValidator or shaders absent)
	@if command -v glslangValidator >/dev/null 2>&1; then \
		for f in gpu/shaders/*.comp; do \
			[ -e "$$f" ] || continue; \
			glslangValidator -V --target-env vulkan1.3 "$$f" -o "$$f.spv"; \
		done; \
	else \
		echo "shaders: glslangValidator not found, skipping (compiled .spv files are committed)"; \
	fi

ci-spdx: ## Verify Apache-2.0 SPDX headers on every Go file
	python3 scripts/add-spdx-headers.py --check

ci-lint: sync-header ## Run golangci-lint across native and js/wasm targets
	golangci-lint --build-tags="" run $(CI_LINT_PKGS)
	GOOS=js GOARCH=wasm CGO_ENABLED=0 golangci-lint run .

ci-test: test ## CI portable pure-Go test tier

ci-race: test-race ## CI race detector tier

ci-gpu: sync-header shaders ## Run Vulkan compute tests against Mesa lavapipe
	@if [ -n "$(CI_GPU_PKGS)" ]; then \
		VK_ICD_FILENAMES=$(LAVAPIPE_ICD) CGO_ENABLED=1 go test -count=1 $(CI_GPU_PKGS); \
	else \
		echo "ci-gpu: no GPU packages enabled yet (M2-F06)"; \
	fi

ci-build: build build-wasm ## Build both native c-shared and browser WASM artifacts

ci-local: ci-spdx ci-lint ci-test ci-race ci-gpu ci-build ## Run the full local CI gate

clean: ## Remove build artifacts and vendored C ABI header
	rm -rf $(OUT) include
