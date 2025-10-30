#include "helpers.cuh"
#include <iostream>

#include <cuda_runtime.h>

void simpleFunc()
{
    std::cout << "Hello from helper\n";
}

void HandleCudaErr(cudaError_t error)
{
    if (error != cudaSuccess)
    {
        std::cout << "CUDA error: " << cudaGetErrorString(error) << std::endl;
    }
}

int GetDeviceProps(int argc, char** argv, cudaDeviceProp& deviceProps)
{
    int cudaDevices = 0;
    HandleCudaErr(cudaGetDeviceCount(&cudaDevices));
    if (cudaDevices < 1)
    {
        std::cout << "There is no available cuda devices\n";
        return -1;
    }
    if (cudaDevices > 1)
    {
        std::cout << "Select one of this cuda devices:\n";
        int currDevice = 0;
        while (currDevice < cudaDevices)
        {
            HandleCudaErr(cudaGetDeviceProperties(&deviceProps, currDevice));
            std::cout << deviceProps.name << std::endl;
            ++currDevice;
        }
        return -1;
    }
    std::cout << "Using default cuda device:\n";
    HandleCudaErr(cudaGetDeviceProperties(&deviceProps, 0));
    std::cout << deviceProps.name << std::endl;
    return 0;
}