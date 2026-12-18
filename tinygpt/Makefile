# Build on Miyabi (login node is fine; the binaries are portable -O3 code):
#   module purge && module load nvidia/25.9 cuda/12.9 && PATH=/work/gt81/share/env/llvm/bin:$PATH
#   make
#
# One source tree, several build variants. Each variant is compiled with its
# own preprocessor switches into its own directory:
#
#   build/<variant>/tinygpt   build/<variant>/check
#
# The switches turn on the parallel code of one stage (wrap your OpenMP
# directives in ops.cc etc. with #ifdef PAR_LINEAR ... #endif, and so on).
# "serial" has no switches and no -fopenmp, so it is always the original code.
#
# To add a variant: append its name to VARIANTS and define FLAGS_<name>.
# ./tinygpt and ./check are links to the serial build (as before).

CXX       = clang++
CXXFLAGS ?= -O3 -Wall -Wextra -std=c++17
OMPFLAGS  = -fopenmp

VARIANTS = serial linear attn other linear_attn all

FLAGS_serial      =
FLAGS_linear      = $(OMPFLAGS) -DPAR_LINEAR
FLAGS_attn        = $(OMPFLAGS) -DPAR_ATTN
FLAGS_other       = $(OMPFLAGS) -DPAR_OTHER
FLAGS_linear_attn = $(OMPFLAGS) -DPAR_LINEAR -DPAR_ATTN
FLAGS_all         = $(OMPFLAGS) -DPAR_LINEAR -DPAR_ATTN -DPAR_OTHER

SRCS    = config.cc data.cc ops.cc model.cc optimizer.cc evaluate.cc prof.cc
HEADERS = config.h data.h ops.h model.h optimizer.h evaluate.h prof.h

all: $(foreach v,$(VARIANTS),build/$(v)/tinygpt build/$(v)/check) tinygpt check

# Rules for one variant. Objects also depend on the Makefile, so editing a
# variant's flags rebuilds it.
define VARIANT_RULES
build/$(1)/%.o: %.cc $(HEADERS) Makefile
	@mkdir -p build/$(1)
	$$(CXX) $$(CXXFLAGS) $$(FLAGS_$(1)) -DBUILD_VARIANT='"$(1)"' -c $$< -o $$@

build/$(1)/tinygpt: build/$(1)/main.o $(SRCS:%.cc=build/$(1)/%.o)
	$$(CXX) $$(CXXFLAGS) $$(FLAGS_$(1)) -o $$@ $$^

build/$(1)/check: build/$(1)/check.o $(SRCS:%.cc=build/$(1)/%.o)
	$$(CXX) $$(CXXFLAGS) $$(FLAGS_$(1)) -o $$@ $$^

$(1): build/$(1)/tinygpt build/$(1)/check
.PHONY: $(1)
endef
$(foreach v,$(VARIANTS),$(eval $(call VARIANT_RULES,$(v))))

tinygpt check: %: build/serial/%
	ln -sf $< $@

clean:
	rm -rf build *.o tinygpt check

.PHONY: all clean
