CXXFLAGS ?= -std=c++20 -O3 -march=native -Wall -Wextra -Wno-unused-parameter
CPPFLAGS += -Iinclude
LDFLAGS  += -pthread
HEADERS  := $(wildcard include/splat/*.hpp)
BIN      := build

.PHONY: all test smoke sanitize bench train clean

# The compiler is make's default (g++, which is Apple clang on macOS).
# Override it with `make CXX=clang++`.
SAN_FLAGS := -fsanitize=address,undefined,float-cast-overflow -fno-sanitize-recover=all

all: $(BIN)/test_rasterizer $(BIN)/bench $(BIN)/train

$(BIN)/%: tests/%.cpp $(HEADERS) | $(BIN)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

$(BIN)/%: tools/%.cpp $(HEADERS) | $(BIN)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

$(BIN):
	mkdir -p $(BIN)

test: $(BIN)/test_rasterizer
	$(BIN)/test_rasterizer

# A few training steps on a tiny scene. It checks that the trainer and its file
# export run; the scores it prints mean nothing.
smoke: $(BIN)/train
	$(BIN)/train --iters 20 --n 500 --width 64 --height 48 --views 8 --test-views 2 --out $(BIN)/smoke

# The same build, tests and smoke run under AddressSanitizer and UBSan.
sanitize:
	$(MAKE) BIN=$(BIN)/sanitize LDFLAGS="-pthread $(SAN_FLAGS)" \
	  CXXFLAGS="-std=c++20 -O1 -g -fno-omit-frame-pointer -Wall -Wextra -Wno-unused-parameter -D_GLIBCXX_ASSERTIONS $(SAN_FLAGS)" \
	  all test smoke

bench: $(BIN)/bench
	$(BIN)/bench

train: $(BIN)/train
	$(BIN)/train

# Extra tests, attached to `all` and `test`.
.PHONY: test-ssim
all: $(BIN)/test_ssim
test: test-ssim
test-ssim: $(BIN)/test_ssim
	$(BIN)/test_ssim

# A few steps with the D-SSIM loss term.
.PHONY: smoke-ssim
smoke: smoke-ssim
smoke-ssim: $(BIN)/train
	$(BIN)/train --ssim 0.2 --iters 20 --n 500 --width 64 --height 48 --views 8 --test-views 2 --out $(BIN)/smoke-ssim

clean:
	rm -rf $(BIN)
