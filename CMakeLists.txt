cmake_minimum_required(VERSION 3.21)

project(my_cuda_samples LANGUAGES CXX CUDA)

add_subdirectory(simple_kernels)

add_executable(main_test main.cu)

target_link_libraries(main_test PRIVATE simple_kernels)
target_include_directories(main_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
