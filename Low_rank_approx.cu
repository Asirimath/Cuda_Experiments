
#include <iostream>
#include <vector>
#include <random>
#include <cmath>
#include <cstdlib>

#include <cuda_runtime.h>
#include <cusolverDn.h>

#define CUDA_CHECK(call) do {                             \
    cudaError_t err = (call);                            \
    if (err != cudaSuccess) {                            \
        std::cerr << cudaGetErrorString(err) << "\n";     \
        std::exit(EXIT_FAILURE);                         \
    }                                                    \
} while (0)

#define SOLVER_CHECK(call) do {                           \
    cusolverStatus_t status = (call);                    \
    if (status != CUSOLVER_STATUS_SUCCESS) {              \
        std::cerr << "cuSOLVER error: " << status << "\n"; \
        std::exit(EXIT_FAILURE);                         \
    }                                                    \
} while (0)

// Construct A1 = sigma1 * u1 * v1^T
__global__ void rankOneKernel( const double* U, const double* S, const double* VT, double* A1, int N) {

    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < (size_t)N * N) {

        int i = idx % N;  // Row
        int j = idx / N;  // Column

        // Column-major layout
        double u1 = U[i];
        double v1 = VT[j * N];

        A1[idx] = S[0] * u1 * v1;
    }
}

int main() {

    constexpr int N = 5000;
    size_t bytes = (size_t)N * N * sizeof(double);

    // 1. Generate a random matrix on CPU
    std::vector<double> h_A(N * N);

    std::mt19937 gen(123);
    std::normal_distribution<double> dist(0.0, 1.0);

    for (double& x : h_A)
        x = dist(gen);

    // 2. Allocate GPU memory
    double *d_A = nullptr, *d_S = nullptr;
    double *d_U = nullptr, *d_VT = nullptr;
    double *d_A1 = nullptr, *d_work = nullptr;
    int* d_info = nullptr;

    CUDA_CHECK(cudaMalloc((void**)&d_A, bytes));
    CUDA_CHECK(cudaMalloc((void**)&d_U, bytes));
    CUDA_CHECK(cudaMalloc((void**)&d_VT, bytes));
    CUDA_CHECK(cudaMalloc((void**)&d_A1, bytes));
    CUDA_CHECK(cudaMalloc((void**)&d_S,
                          N * sizeof(double)));
    CUDA_CHECK(cudaMalloc((void**)&d_info,
                          sizeof(int)));

    CUDA_CHECK(cudaMemcpy(
        d_A, h_A.data(), bytes,
        cudaMemcpyHostToDevice
    ));

    // 3. Create cuSOLVER handle
    cusolverDnHandle_t solver;
    SOLVER_CHECK(cusolverDnCreate(&solver));

    // 4. Allocate SVD workspace
    int lwork = 0;

    SOLVER_CHECK(cusolverDnDgesvd_bufferSize(
        solver, N, N, &lwork
    ));

    CUDA_CHECK(cudaMalloc(
        (void**)&d_work,
        (size_t)lwork * sizeof(double)
    ));

    // 5. Compute singular values and vectors
    SOLVER_CHECK(cusolverDnDgesvd(
        solver,
        'S', 'S',
        N, N,
        d_A, N,
        d_S,
        d_U, N,
        d_VT, N,
        d_work, lwork,
        nullptr,
        d_info
    ));

    int info = 0;

    CUDA_CHECK(cudaMemcpy(
        &info, d_info, sizeof(int),
        cudaMemcpyDeviceToHost
    ));

    if (info != 0) {
        std::cerr << "SVD failed: " << info << "\n";
        return 1;
    }

    // 6. Construct rank-one approximation on GPU
    int threads = 256;
    size_t total = (size_t)N * N;
    int blocks = (int)((total + threads - 1) / threads);
    
    std:: cout<< blocks;

    rankOneKernel<<<blocks, threads>>>(
        d_U, d_S, d_VT, d_A1, N
    );

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // 7. Retrieve results
    double sigma1 = 0.0;
    std::vector<double> h_A1(N * N);

    CUDA_CHECK(cudaMemcpy(
        &sigma1, d_S, sizeof(double),
        cudaMemcpyDeviceToHost
    ));

    CUDA_CHECK(cudaMemcpy(
        h_A1.data(), d_A1, bytes,
        cudaMemcpyDeviceToHost
    ));

    // 8. Calculate relative approximation error
    double error_sq = 0.0;
    double norm_sq = 0.0;

    for (size_t k = 0; k < total; ++k) {
        double diff = h_A[k] - h_A1[k];
        error_sq += diff * diff;
        norm_sq += h_A[k] * h_A[k];
    }

    std::cout << "Largest singular value: "
              << sigma1 << "\n";

    std::cout << "Relative Frobenius error: "
              << std::sqrt(error_sq / norm_sq) << "\n";

    // 9. Release resources
    cudaFree(d_A);
    cudaFree(d_S);
    cudaFree(d_U);
    cudaFree(d_VT);
    cudaFree(d_A1);
    cudaFree(d_work);
    cudaFree(d_info);

    cusolverDnDestroy(solver);

    return 0;
}
