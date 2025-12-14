cmake_minimum_required(VERSION 3.28)
project(bench_part2 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(benchmark REQUIRED)
find_package(OpenCL REQUIRED)

add_executable(bench_part2 bench_part2.cpp)
target_include_directories(bench_part2 PRIVATE ${CMAKE_SOURCE_DIR}/../.. ${CMAKE_SOURCE_DIR}/../../include)
target_link_libraries(bench_part2 PRIVATE benchmark::benchmark benchmark::benchmark_main OpenCL::OpenCL)
target_compile_options(bench_part2 PRIVATE -O3 -march=native -funroll-loops -fno-fast-math)