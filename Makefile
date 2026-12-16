CXX ?= c++
ifeq ($(shell uname -s),Darwin)
LIB = packed.dylib
FLAGS = -dynamiclib
else
LIB = packed.so
FLAGS = -shared
endif

$(LIB): packed.cpp
	$(CXX) -std=c++17 -O3 -fPIC -ffp-contract=fast $(FLAGS) $< -o $@
