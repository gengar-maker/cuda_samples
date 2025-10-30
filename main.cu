#include "helpers.cuh"
#include "simpleKernels.cuh"

#include <vector>
#include <iostream>
#include <inttypes.h>
#include <numeric>
#include <chrono>

#include <cuda_runtime.h>

using type = float;

#define MAX_STREAMS 10
#define REPETITIONS 100

int GPUVectorAddTest(int argc, char** argv)
{
    if (argc < 2)
    {
        std::cout << "Usage: " << argv[0] << " elements_count\n";
        return EXIT_SUCCESS;
    }

    cudaDeviceProp deviceProps;

    int deviceStatus = GetDeviceProps(argc, argv, deviceProps);

    if (deviceStatus) return EXIT_FAILURE;

    size_t deviceMem = deviceProps.totalGlobalMem;
    // int warpSize = deviceProps.warpSize;

    const size_t count = atoll(argv[1]);
    type* h_a = nullptr;
    type* h_b = nullptr;
    type* h_c = nullptr;
    
    HandleCudaErr(cudaMallocHost((void **)&h_a, count * sizeof(type)));
    HandleCudaErr(cudaMallocHost((void **)&h_b, count * sizeof(type)));
    HandleCudaErr(cudaMallocHost((void **)&h_c, count * sizeof(type)));

    std::cout << "Allocated " << (count * sizeof(type)) / (1024 * 1024) * 3 << " Mbytes on CPU\n";

    std::iota(h_a, h_a + count, 1);
    std::iota(h_b, h_b + count, 1);

    cudaEvent_t eventStart, eventStop;

    HandleCudaErr(cudaEventCreate(&eventStart));
    HandleCudaErr(cudaEventCreate(&eventStop));

    cudaStream_t* streams = (cudaStream_t *)malloc(sizeof(cudaStream_t) * MAX_STREAMS);

    for (int i = 0; i < MAX_STREAMS; ++i)
    {
        HandleCudaErr(cudaStreamCreate(&(streams[i])));
    }

    float* d_a;
    float* d_b;
    float* d_c;

    size_t allocationSize = count * sizeof(type) * 3;
    if (allocationSize > deviceMem)
    {
        std::cout << "Exceeded max global memory size\n";
        return EXIT_FAILURE;
    }

    HandleCudaErr(cudaMalloc((void**)&d_a, count * sizeof(type)));
    HandleCudaErr(cudaMalloc((void**)&d_b, count * sizeof(type)));
    HandleCudaErr(cudaMalloc((void**)&d_c, count * sizeof(type)));

    std::cout << "Allocated " << allocationSize / (1024 * 1024) << " Mbytes on GPU\n";

    for (int i = 1; i <= MAX_STREAMS; ++i)
    {
        size_t countPerStream = count / i;
            size_t remainder = count % i;

            int threadsPerBlock = 256;
            int blocksPerGrid   = (countPerStream + threadsPerBlock - 1) / threadsPerBlock;

        std::chrono::_V2::system_clock::time_point startCpu;
        std::chrono::_V2::system_clock::time_point stopCpu;

        for (int j = 0; j < REPETITIONS; ++j)
        {
            HandleCudaErr(cudaEventRecord(eventStart, 0));
            startCpu = std::chrono::high_resolution_clock::now();

            // for (int j = 0; j < i; ++j)
            // {
            //     HandleCudaErr(cudaMemcpyAsync(d_a + countPerStream * j, h_a + countPerStream * j, countPerStream * sizeof(type), cudaMemcpyHostToDevice, streams[j]));
            //     HandleCudaErr(cudaMemcpyAsync(d_b + countPerStream * j, h_b + countPerStream * j, countPerStream * sizeof(type), cudaMemcpyHostToDevice, streams[j]));
            //     vectorAdd<<<blocksPerGrid, threadsPerBlock, 0, streams[j]>>>(d_a + countPerStream * j, d_b + countPerStream * j, d_c + countPerStream * j, countPerStream);
            //     HandleCudaErr(cudaMemcpyAsync(h_c + countPerStream * j, d_c + countPerStream * j, countPerStream * sizeof(type), cudaMemcpyDeviceToHost, streams[j]));
            // }

            // if (remainder > 0)
            // {
            //     HandleCudaErr(cudaMemcpyAsync(d_a + (count - remainder), h_a + (count - remainder), remainder * sizeof(type), cudaMemcpyHostToDevice, streams[0]));
            //     HandleCudaErr(cudaMemcpyAsync(d_b + (count - remainder), h_b + (count - remainder), remainder * sizeof(type), cudaMemcpyHostToDevice, streams[0]));
            //     vectorAdd<<<blocksPerGrid, threadsPerBlock, 0, streams[0]>>>(d_a + (count - remainder), d_b + (count - remainder), d_c + (count - remainder), remainder);
            //     HandleCudaErr(cudaMemcpyAsync(h_c + (count - remainder), d_c + (count - remainder), remainder * sizeof(type), cudaMemcpyDeviceToHost, streams[0]));
            // }

            for (int j = 0; j < i; ++j)
            {
                HandleCudaErr(cudaMemcpyAsync(d_a + countPerStream * j, h_a + countPerStream * j, countPerStream * sizeof(type), cudaMemcpyHostToDevice, streams[j]));
                HandleCudaErr(cudaMemcpyAsync(d_b + countPerStream * j, h_b + countPerStream * j, countPerStream * sizeof(type), cudaMemcpyHostToDevice, streams[j]));
            }
            if (remainder > 0)
            {
                HandleCudaErr(cudaMemcpyAsync(d_a + (count - remainder), h_a + (count - remainder), remainder * sizeof(type), cudaMemcpyHostToDevice, streams[0]));
                HandleCudaErr(cudaMemcpyAsync(d_b + (count - remainder), h_b + (count - remainder), remainder * sizeof(type), cudaMemcpyHostToDevice, streams[0]));
            }

            for (int j = 0; j < i; ++j)
            {
                vectorAdd<<<blocksPerGrid, threadsPerBlock, 0, streams[j]>>>(d_a + countPerStream * j, d_b + countPerStream * j, d_c + countPerStream * j, countPerStream);
            }
            if (remainder > 0)
            {
                vectorAdd<<<blocksPerGrid, threadsPerBlock, 0, streams[0]>>>(d_a + (count - remainder), d_b + (count - remainder), d_c + (count - remainder), remainder);
            }

            for (int j = 0; j < i; ++j)
            {
                HandleCudaErr(cudaMemcpyAsync(h_c + countPerStream * j, d_c + countPerStream * j, countPerStream * sizeof(type), cudaMemcpyDeviceToHost, streams[j]));
            }
            if (remainder > 0)
            {
                HandleCudaErr(cudaMemcpyAsync(h_c + (count - remainder), d_c + (count - remainder), remainder * sizeof(type), cudaMemcpyDeviceToHost, streams[0]));
            }

            HandleCudaErr(cudaEventRecord(eventStop, 0));
            HandleCudaErr(cudaEventSynchronize(eventStop));
            stopCpu = std::chrono::high_resolution_clock::now();
        }

        std::cout << "Last cuda error:\n";
        HandleCudaErr(cudaGetLastError());

        float millisecs = 0;
        HandleCudaErr(cudaEventElapsedTime(&millisecs, eventStart, eventStop));

        float epsilon = 1e-6;

        for (size_t i = 0; i < count; ++i)
        {
            if (fabs(h_a[i] + h_b[i] - h_c[i]) > epsilon)
            {
                std::cout << "Error while cuda computing: on pos " << i << " diff: " << h_a[i] + h_b[i] - h_c[i] << std::endl;
                return EXIT_FAILURE;
            }
        }

        memset(h_c, 0, count * sizeof(type));
        cudaMemset(d_a, 0, count * sizeof(type));
        cudaMemset(d_b, 0, count * sizeof(type));
        cudaMemset(d_c, 0, count * sizeof(type));

        std::cout << "GPU executed successfully\n";
        std::cout << "Elapsed time: " << millisecs << " ms" << std::endl;
        std::cout << "Elapsed time from cpu: " << std::chrono::duration_cast<std::chrono::milliseconds>(stopCpu - startCpu).count() << " ms" << std::endl;
    }


    HandleCudaErr(cudaFree(d_a));
    HandleCudaErr(cudaFree(d_b));
    HandleCudaErr(cudaFree(d_c));

    HandleCudaErr(cudaFreeHost(h_a));
    HandleCudaErr(cudaFreeHost(h_b));
    HandleCudaErr(cudaFreeHost(h_c));

    HandleCudaErr(cudaEventDestroy(eventStart));
    HandleCudaErr(cudaEventDestroy(eventStop));

    return EXIT_SUCCESS;
}

int GPUMatrixTransposeTest(int argc, char** argv)
{
    if (argc < 3)
    {
        std::cout << "Usage: " << argv[0] << " src_matr_width src_matr_height \n";
        return EXIT_SUCCESS;
    }

    cudaDeviceProp deviceProps;

    int deviceStatus = GetDeviceProps(argc, argv, deviceProps);

    if (deviceStatus) return EXIT_FAILURE;

    // size_t deviceMem = deviceProps.totalGlobalMem;

    size_t srcWidth = std::atol(argv[1]);
    size_t srcHeight = std::atol(argv[2]);

    size_t matrSize = srcWidth * srcHeight;

    type *srcMatr, *dstMatr;

    HandleCudaErr(cudaMallocHost((void**) &srcMatr, matrSize * sizeof(type)));
    HandleCudaErr(cudaMallocHost((void**) &dstMatr, matrSize * sizeof(type)));

    std::cout << "Allocated host memory\n";

    std::iota(srcMatr, srcMatr + matrSize, 0);

    type *devSrc, *devDst;
    size_t pitchSrc = 0;
    size_t pitchDst = 0;
    HandleCudaErr(cudaMallocPitch((void **) &devSrc, &pitchSrc, srcWidth * sizeof(type), srcHeight));
    HandleCudaErr(cudaMallocPitch((void **) &devDst, &pitchDst, srcHeight * sizeof(type), srcWidth));

    cudaEvent_t eventStart, eventStop;

    HandleCudaErr(cudaEventCreate(&eventStart));
    HandleCudaErr(cudaEventCreate(&eventStop));

    HandleCudaErr(cudaEventRecord(eventStart, 0));

    HandleCudaErr(cudaMemcpy2DAsync(devSrc, pitchSrc, srcMatr, srcWidth * sizeof(type), srcWidth * sizeof(type), srcHeight, cudaMemcpyDefault, 0));

    int threadsPerBlock = BLOCK_SIZE;
    int blocksPerGridX = (srcWidth + threadsPerBlock - 1) / threadsPerBlock;
    int blocksPerGridY = (srcHeight + threadsPerBlock - 1) / threadsPerBlock;

    dim3 blockSize(threadsPerBlock, threadsPerBlock);
    dim3 gridSize(blocksPerGridX, blocksPerGridY);

    matrixTranspose<<<gridSize, blockSize, 0, 0>>>(devSrc, devDst, pitchSrc, pitchDst, srcWidth, srcHeight);

    HandleCudaErr(cudaMemcpy2DAsync(dstMatr, srcHeight * sizeof(type), devDst, pitchDst, srcHeight * sizeof(type), srcWidth, cudaMemcpyDefault, 0));

    HandleCudaErr(cudaEventRecord(eventStop, 0));

    HandleCudaErr(cudaEventSynchronize(eventStop));
    std::cout << "Last cuda error:\n";
    HandleCudaErr(cudaGetLastError());

    float millisecs = 0;
    HandleCudaErr(cudaEventElapsedTime(&millisecs, eventStart, eventStop));

    // for (size_t i = 0; i < srcHeight; ++i)
    // {
    //     for (size_t j = 0; j < srcWidth; ++j)
    //     {
    //         std::cout << srcMatr[j + i * srcWidth] << ' ';
    //     }
    //     std::cout << std::endl;
    // }

    // for (size_t i = 0; i < srcWidth; ++i)
    // {
    //     for (size_t j = 0; j < srcHeight; ++j)
    //     {
    //         std::cout << dstMatr[j + i * srcHeight] << ' ';
    //     }
    //     std::cout << std::endl;
    // }

    for (size_t i = 0; i < srcHeight; ++i)
    {
        for (size_t j = 0; j < srcWidth; ++j)
        {
            if (srcMatr[j + i * srcWidth] != dstMatr[i + j * srcHeight])
            {
                std::cout << "Error while transpose\n";
                return EXIT_FAILURE;
            }
        }
    }

    std::cout << "GPU executed successfully\n";
    std::cout << "Elapsed time: " << millisecs << " ms" << std::endl;

    return EXIT_SUCCESS;
}

int main(int argc, char** argv)
{
    return GPUMatrixTransposeTest(argc, argv);
}