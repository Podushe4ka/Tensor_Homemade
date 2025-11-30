cmake_minimum_required(VERSION 3.28)
project(homework VERSION 0.0.1 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include_directories(${CMAKE_SOURCE_DIR}/include/part1)
enable_testing()

add_subdirectory(tests/part1)
add_subdirectory(benchmarks/part1)

add_subdirectory(tests/part2)
add_subdirectory(benchmarks/part2)

add_subdirectory(tests/part3)
add_subdirectory(benchmarks/part3)

