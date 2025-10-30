#pragma once

#include <cuda_runtime.h>

#define TILE_SIZE 16
#define BLOCK_SIZE 16

__global__ void vectorAdd(const float* a, const float* b, float* c, size_t arrSize);
__global__ void matrixTranspose(float* srcMatr, float* dstMatr, size_t srcPitch, size_t dstPitch, size_t width, size_t height);