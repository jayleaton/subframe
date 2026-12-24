CC ?= cc
CFLAGS ?= -std=c11 -O2 -Wall -Wextra -Werror -Wpedantic -Wpadded -fPIC
INCLUDES := -I../../include

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
LIB_EXT := dylib
SHARED_FLAGS := -dynamiclib
else
LIB_EXT := so
SHARED_FLAGS := -shared
endif

TARGET := libmodel_core.$(LIB_EXT)

.PHONY: all clean

all: $(TARGET)

$(TARGET): src/core.c ../../include/recipe_core.h
	$(CC) $(CFLAGS) $(INCLUDES) $(SHARED_FLAGS) -o $@ src/core.c

clean:
	rm -f libmodel_core.so libmodel_core.dylib
