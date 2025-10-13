cmake_minimum_required(VERSION 3.28)
project(tests_part1 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(GTest REQUIRED)

add_executable(tests_part1 tests_part1.cpp)
target_include_directories(tests_part1 PRIVATE ${CMAKE_SOURCE_DIR}/../.. ${CMAKE_SOURCE_DIR}/../../include)
target_link_libraries(tests_part1 PRIVATE GTest::gtest_main)

add_test(NAME part1_tests COMMAND tests_part1)
