cmake_minimum_required(VERSION 3.28)
project(tests_part2 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(GTest REQUIRED)
find_package(OpenCL REQUIRED)

add_executable(tests_part2 tests_part2.cpp)
target_include_directories(tests_part2 PRIVATE ${CMAKE_SOURCE_DIR}/../.. ${CMAKE_SOURCE_DIR}/../../include)
target_link_libraries(tests_part2 PRIVATE GTest::gtest_main OpenCL::OpenCL)

add_test(NAME part2_tests COMMAND tests_part2)