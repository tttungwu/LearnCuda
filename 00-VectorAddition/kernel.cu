
#include "cuda_runtime.h"
#include "device_launch_parameters.h"

#include <stdio.h>

#define USE_CUDA

__global__
void vecAddKernel(float* A, float* B, float* C, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
    {
        C[i] = A[i] + B[i];
    }
}

void vecAdd(float* A_h, float* B_h, float* C_h, int n)
{
#if defined(USE_CUDA)
    float *A_d, *B_d, *C_d;
    int size = n * sizeof(float);

    cudaMalloc((void**)&A_d, size);
	cudaMalloc((void**)&B_d, size);
    cudaMalloc((void**)&C_d, size);

    cudaMemcpy(A_d, A_h, size, cudaMemcpyHostToDevice);
	cudaMemcpy(B_d, B_h, size, cudaMemcpyHostToDevice);

    vecAddKernel<<<(n + 255) / 256, 256>>>(A_d, B_d, C_d, n);

    cudaMemcpy(C_h, C_d, size, cudaMemcpyDeviceToHost);

    cudaFree(A_d);
    cudaFree(B_d);
    cudaFree(C_d);
#else
    for (int i = 0; i < n; ++i)
    {
        C_h[i] = A_h[i] + B_h[i];
    }
#endif
}

int main()
{
    const int arraySize = 5;
    float a[arraySize] = { 1.0, 2.0, 3.0, 4.0, 5.0 };
    float b[arraySize] = { 10.0, 20.0, 30.0, 40.0, 50.0 };
    float c[arraySize] = { 0 };

    vecAdd(a, b, c, arraySize);

    printf("{1.0,2.0,3.0,4.0,5.0} + {10.0,20.0,30.0,40.0,50.0} = {%f,%f,%f,%f,%f}\n",
        c[0], c[1], c[2], c[3], c[4]);

    return 0;
}
