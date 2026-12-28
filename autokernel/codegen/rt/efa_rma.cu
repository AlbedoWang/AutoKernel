#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <cuda_runtime.h>
#include <nvshmem.h>
#include <nvshmemx.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;

static py::bytes unique_id() {
    nvshmemx_uniqueid_t id = NVSHMEMX_UNIQUEID_INITIALIZER;
    if (nvshmemx_get_uniqueid(&id)) throw std::runtime_error("nvshmemx_get_uniqueid");
    return py::bytes(reinterpret_cast<char*>(&id), sizeof(id));
}

static uintptr_t init(int rank, int world, const std::string& bytes, size_t size) {
    nvshmemx_uniqueid_t id;
    if (bytes.size() != sizeof(id)) throw std::invalid_argument("NVSHMEM unique id size");
    std::memcpy(&id, bytes.data(), sizeof(id));
    nvshmemx_init_attr_t attr = NVSHMEMX_INIT_ATTR_INITIALIZER;
    if (nvshmemx_set_attr_uniqueid_args(rank, world, &id, &attr) ||
        nvshmemx_init_attr(NVSHMEMX_INIT_WITH_UNIQUEID, &attr) ||
        nvshmem_my_pe() != rank || nvshmem_n_pes() != world)
        throw std::runtime_error("NVSHMEM rank initialization");
    void* base = nvshmem_calloc(1, size);
    if (!base) throw std::bad_alloc();
    nvshmem_barrier_all();
    return reinterpret_cast<uintptr_t>(base);
}

// A single warp submits independent requests to the EFA proxy. No polling here.
__global__ void issue_stripes(char* tx, char* rx, size_t bytes, uint64_t* flag,
                              int peer, size_t parts) {
    for (size_t i = threadIdx.x; i < parts; i += blockDim.x) {
        size_t begin = i * bytes / parts;
        size_t end = (i + 1) * bytes / parts;
        nvshmem_putmem_signal_nbi(rx + begin, tx + begin, end - begin,
                                 flag, 1, NVSHMEM_SIGNAL_ADD, peer);
    }
}

static void exchange(uintptr_t tx, uintptr_t rx, size_t bytes, uintptr_t ready,
                     int peer, size_t rails, uintptr_t handle) {
    auto stream = reinterpret_cast<cudaStream_t>(handle);
    auto* flag = reinterpret_cast<uint64_t*>(ready);
    size_t parts = std::min(rails, bytes);
    issue_stripes<<<1, 32, 0, stream>>>(reinterpret_cast<char*>(tx),
        reinterpret_cast<char*>(rx), bytes, flag, peer, parts);
    auto launch = cudaGetLastError();
    if (launch != cudaSuccess) throw std::runtime_error(cudaGetErrorString(launch));
    nvshmemx_signal_wait_until_on_stream(flag, NVSHMEM_CMP_EQ, parts, stream);
    auto err = cudaMemsetAsync(flag, 0, sizeof(*flag), stream);
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
}

static void close_arena(uintptr_t base) {
    nvshmem_barrier_all();
    nvshmem_free(reinterpret_cast<void*>(base));
    nvshmem_finalize();
}

PYBIND11_MODULE(ak_efa_rma, m) {
    m.def("unique_id", &unique_id);
    m.def("init", &init);
    m.def("exchange", &exchange);
    m.def("quiet", [](uintptr_t stream) {
        nvshmemx_quiet_on_stream(reinterpret_cast<cudaStream_t>(stream));
    });
    m.def("close", &close_arena);
}
