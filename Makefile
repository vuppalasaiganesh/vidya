CXX ?= c++
PYTHON ?= python3
ifeq ($(shell uname -s),Darwin)
LIB = packed.dylib
FLAGS = -dynamiclib
else
LIB = packed.so
FLAGS = -shared
endif

$(LIB): packed.cpp
	$(CXX) -std=c++17 -O3 -fPIC -ffp-contract=fast $(FLAGS) $< -o $@

.PHONY: test test-fast clean

test: $(LIB)
	$(PYTHON) -m unittest discover -s . -p "test_*.py" -v

test-fast:
	$(PYTHON) -m unittest test_remote_browser test_plugins test_documents_universal test_senses_and_voice test_workflows_and_github test_safety -v

clean:
	rm -f packed.so packed.dylib
