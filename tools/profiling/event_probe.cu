// Task-runtime event microbenchmarks (ported from the H100 task-runtime P0 probe, event-probe.cu, kinds 0 and 1).
// Feeds syncs.event_hop and syncs.task_dispatch (fitted by hw_probe.py). Timed in-kernel with %globaltimer (ns).
//   kind 0  event_round_trip: CTA 0 and CTA 1 (on two different SMs, checked via %smid) bounce a flag `count` times
//           with st.release.gpu / ld.acquire.gpu; out[id] = elapsed ns of CTA id, out[2 + id] = its SM id
//   kind 1  dispatch_probe: 32 CTAs x 128 threads run `count` task steps; mode 0 uses the loop index as the task id,
//           mode 1 reads the id from a task table in global memory (thread 0 loads, __syncthreads broadcasts);
//           out[2 * cta] = elapsed ns, out[2 * cta + 1] = checksum of the ids
// Build: nvcc -O3 -std=c++17 -arch=sm_90 -shared -Xcompiler -fPIC event_probe.cu -o event_probe.so
#include <cuda_runtime.h>
#include <cstdint>

__device__ uint64_t timer() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ void release(unsigned* p, unsigned value) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(value) : "memory");
}

__device__ bool wait_until(const unsigned* p, unsigned value) {
    uint64_t start = timer();
    unsigned found;
    do {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(found) : "l"(p) : "memory");
        if (found == value) return true;
        __nanosleep(64);
    } while (timer() - start < 10000000);
    return false;
}

__global__ void event_round_trip(unsigned* flags, uint64_t* result, int rounds) {
    if (threadIdx.x != 0) return;
    const int id = blockIdx.x;
    unsigned sm;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    result[2+id] = sm;
    const uint64_t start = timer();
    for (unsigned i = 1; i <= unsigned(rounds); ++i) {
        if (id == 0) release(flags, i);
        if (!wait_until(flags + (1-id), i)) {
            result[id] = 0;
            return;
        }
        if (id == 1) release(flags+1, i);
    }
    result[id] = timer() - start;
}

template<bool Indirect>
__global__ void dispatch_probe(const int* list, uint64_t* out, int rounds) {
    __shared__ int task;
    unsigned acc = 0;
    const uint64_t start = timer();
    for (int i = 0; i < rounds; ++i) {
        int id = i;
        if constexpr (Indirect) {
            if (threadIdx.x == 0) task = ((const volatile int*)list)[i];
            __syncthreads();
            id = task;
        }
        acc += unsigned(id) ^ threadIdx.x;
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        out[2*blockIdx.x] = timer() - start;
        out[2*blockIdx.x+1] = acc;
    }
}

extern "C" int sample(int kind, const int* list, unsigned* flags, uint64_t* out, int count, int mode, void* stream) {
    auto s = static_cast<cudaStream_t>(stream);
    if (kind == 0) {
        auto e = cudaMemsetAsync(flags, 0, 8, s);
        if (e != cudaSuccess) return e;
        event_round_trip<<<2,128,0,s>>>(flags,out,count);
    } else if (kind == 1) {
        if (mode) dispatch_probe<true><<<32,128,0,s>>>(list,out,count);
        else dispatch_probe<false><<<32,128,0,s>>>(list,out,count);
    } else {
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
