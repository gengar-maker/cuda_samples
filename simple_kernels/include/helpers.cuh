#pragma once

void simpleFunc();
void HandleCudaErr(cudaError_t error);

int GetDeviceProps(int argc, char** argv, cudaDeviceProp& deviceProps);