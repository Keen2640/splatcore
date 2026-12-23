CXX      ?= clang++
CXXFLAGS ?= -std=c++20 -O3 -march=native -Wall -Wextra -Wno-unused-parameter
CPPFLAGS += -Iinclude
LDFLAGS  += -pthread
HEADERS  := $(wildcard include/splat/*.hpp)
BIN      := build

.PHONY: all test bench train clean

all: $(BIN)/test_rasterizer $(BIN)/bench $(BIN)/train

$(BIN)/%: tests/%.cpp $(HEADERS) | $(BIN)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

$(BIN)/%: tools/%.cpp $(HEADERS) | $(BIN)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

$(BIN):
	mkdir -p $(BIN)

test: $(BIN)/test_rasterizer
	./$(BIN)/test_rasterizer

bench: $(BIN)/bench
	./$(BIN)/bench

train: $(BIN)/train
	./$(BIN)/train

clean:
	rm -rf $(BIN)
