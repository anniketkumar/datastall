CFLAGS ?= -O2 -g -Wall -Wextra
libdatastall.so: trace.c
	$(CC) $(CFLAGS) -fPIC -shared -o $@ $< -ldl -pthread
