NVCC := /usr/local/cuda/bin/nvcc
ARCH ?= sm_75
NVCCFLAGS := -O3 -std=c++17 -arch=$(ARCH) -Xcompiler "-O3 -march=native -fopenmp -Wall -Wextra" -lgomp

all: wave-gpu

wave-gpu: src/wave_gpu.cu
	$(NVCC) $(NVCCFLAGS) src/wave_gpu.cu -o wave-gpu

clean:
	rm -f wave-gpu

.PHONY: all clean
