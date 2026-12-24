#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace {
void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

__global__ void square(int* value) {
    *value *= *value;
}
}

int main() {
    int device;
    check(cudaGetDevice(&device), "cudaGetDevice");
    cudaDeviceProp info{};
    check(cudaGetDeviceProperties(&info, device), "cudaGetDeviceProperties");
    if (info.major != 7 || info.minor != 0) {
        std::fprintf(stderr, "Expected SM70, found %s (compute capability %d.%d)\n",
                     info.name, info.major, info.minor);
        return EXIT_FAILURE;
    }

    int value = 7;
    int* gpu_value = nullptr;
    check(cudaMalloc(&gpu_value, sizeof(value)), "cudaMalloc");
    check(cudaMemcpy(gpu_value, &value, sizeof(value), cudaMemcpyHostToDevice), "copy to GPU");
    square<<<1, 1>>>(gpu_value);
    check(cudaGetLastError(), "square launch");
    check(cudaMemcpy(&value, gpu_value, sizeof(value), cudaMemcpyDeviceToHost), "copy from GPU");
    check(cudaFree(gpu_value), "cudaFree");

    if (value != 49) {
        std::fprintf(stderr, "Expected 49 from the GPU, got %d\n", value);
        return EXIT_FAILURE;
    }
    std::printf("%s (SM70): GPU returned %d\n", info.name, value);
}
