cmake_minimum_required(VERSION 3.20)
project(input_touch_regression C)
# The on-screen controls (src/input/touch_input.c): fingers in, a pad state
# and shapes out. No SDL and no window, so it builds and runs on every host.
set(CMAKE_C_STANDARD 11)
enable_testing()
add_executable(input_touch_test test_main.c ../../src/input/touch_input.c)
target_include_directories(input_touch_test PRIVATE ../../src/input ../../src)
if(NOT MSVC)
    find_package(Threads REQUIRED)
    target_link_libraries(input_touch_test PRIVATE m Threads::Threads)
endif()
add_test(NAME input_touch COMMAND input_touch_test)
