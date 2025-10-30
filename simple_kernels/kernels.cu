#include "simpleKernels.cuh"
#include <stdio.h>

__global__ void vectorAdd(const float* a, const float* b, float* c, size_t arrSize)
{
    size_t idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx < arrSize)
    {
        c[idx] = a[idx] + b[idx];
    }
}

__global__ void matrixTranspose(float* srcMatr, float* dstMatr, size_t srcPitch, size_t dstPitch, size_t width, size_t height)
{
    // __shared__ float tile[TILE_SIZE][TILE_SIZE+1];
    size_t tile_x = threadIdx.x;
    size_t tile_y = threadIdx.y;

    size_t x = blockIdx.x * TILE_SIZE + tile_x;
    size_t y = blockIdx.y * TILE_SIZE + tile_y;

    size_t srcWidth = srcPitch / sizeof(float);
    size_t dstWidth = dstPitch / sizeof(float);

    for (size_t j = 0; j < TILE_SIZE; j+= BLOCK_SIZE)
    for (size_t k = 0; k < TILE_SIZE; k+= BLOCK_SIZE)
    {
        if ((x + k) < width && (y + j) < height)
            // tile[tile_x + k][tile_y + j] = srcMatr[(y + j) * srcWidth + (x + k)];
            dstMatr[(x + k) * dstWidth + (y + j)] = srcMatr[(y + j) * srcWidth + (x + k)];
    }

    // __syncthreads();

    // x = blockIdx.y * TILE_SIZE + threadIdx.x;
    // y = blockIdx.x * TILE_SIZE + threadIdx.y;

    // for (int j = 0; j < TILE_SIZE; j+= BLOCK_SIZE)
    // for (int k = 0; k < TILE_SIZE; k+= BLOCK_SIZE)
    // {
    //     if ((y + j) < width && (x + k) < height)
    //         dstMatr[(y + j) * dstWidth + (x + k)] = tile[tile_y + j][tile_x + k];
    // }
}