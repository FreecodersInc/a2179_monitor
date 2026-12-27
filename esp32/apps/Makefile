# Build native Xtensa Handheld OS programs (.hos) on the host.
#   make            build all esp32/apps/checks/*.c into esp32/apps/build/
OUT ?= build

all:
	python3 build_apps.py --out-dir $(OUT)

clean:
	rm -rf $(OUT)

.PHONY: all clean
