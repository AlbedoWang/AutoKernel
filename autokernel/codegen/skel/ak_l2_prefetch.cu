#include <cstdint>
#include <cuda_runtime.h>

static constexpr unsigned line_bytes = 128;
static constexpr unsigned block_threads = 128;

__global__ void l2_prefetch(uintptr_t begin, uint64_t size) {
    const uintptr_t first_line = begin & ~(uintptr_t(line_bytes) - 1);
    const uint64_t line = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uintptr_t address = line ? first_line + line * line_bytes : begin;
    if (address - begin < size)
        asm volatile("prefetch.global.L2 [%0];" :: "l"(address));
}

extern "C" __attribute__((visibility("default")))
int ak_l2_prefetch(uint64_t pointer, uint64_t size, uint64_t stream) {
    const uint64_t lines = ((pointer % line_bytes) + size + line_bytes - 1) / line_bytes;
    if (size)
        l2_prefetch<<<(lines + block_threads - 1) / block_threads, block_threads, 0,
                      reinterpret_cast<cudaStream_t>(stream)>>>(pointer, size);
    return cudaPeekAtLastError();
}
