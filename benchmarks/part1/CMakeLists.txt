cmake_minimum_required(VERSION 3.28)
project(bench_part1 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(benchmark REQUIRED)

add_executable(bench_part1 bench_part1.cpp)
target_include_directories(bench_part1 PRIVATE ${CMAKE_SOURCE_DIR}/../.. ${CMAKE_SOURCE_DIR}/../../include)
target_link_libraries(bench_part1 PRIVATE benchmark::benchmark)
target_compile_options(bench_part1 PRIVATE -O3 -march=native -funroll-loops -fno-fast-math)