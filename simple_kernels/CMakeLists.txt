add_library(simple_kernels STATIC
  kernels.cu
  helpers.cu)

target_include_directories(simple_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)