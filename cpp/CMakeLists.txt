cmake_minimum_required(VERSION 3.16)
project(botsort_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenCV REQUIRED COMPONENTS core imgproc video calib3d imgcodecs)
find_package(nlohmann_json 3.11.3 CONFIG REQUIRED)

add_library(botsort
  src/config.cpp
  src/botsort_kalman.cpp
  src/botsort_matching.cpp
  src/botsort_track.cpp
  src/botsort_gmc.cpp
  src/botsort_tracker.cpp
)

target_include_directories(botsort
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
  PRIVATE ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(botsort PUBLIC ${OpenCV_LIBS})

enable_testing()

add_executable(test_config tests/test_main.cpp tests/test_config.cpp)
target_link_libraries(test_config PRIVATE botsort)
add_test(NAME test_config COMMAND test_config)

add_executable(test_kalman tests/test_kalman.cpp)
target_include_directories(test_kalman PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(test_kalman PRIVATE botsort)
add_test(NAME test_kalman COMMAND test_kalman)

add_executable(test_matching tests/test_matching.cpp)
target_include_directories(test_matching PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(test_matching PRIVATE botsort)
add_test(NAME test_matching COMMAND test_matching)

add_executable(test_gmc tests/test_gmc.cpp)
target_include_directories(test_gmc PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(test_gmc PRIVATE botsort)
add_test(NAME test_gmc COMMAND test_gmc)

add_executable(test_tracker tests/test_tracker.cpp)
target_include_directories(test_tracker PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(test_tracker PRIVATE botsort)
add_test(NAME test_tracker COMMAND test_tracker)

add_executable(botsort_cli demo/botsort_cli.cpp)
target_link_libraries(botsort_cli PRIVATE botsort nlohmann_json::nlohmann_json)

add_test(
  NAME test_cli
  COMMAND sh ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cli.sh
          $<TARGET_FILE:botsort_cli>
          ${CMAKE_CURRENT_SOURCE_DIR}/demo/sample_frames.json
          ${CMAKE_CURRENT_SOURCE_DIR}/demo/ssv_contract_frames.json
          ${CMAKE_CURRENT_SOURCE_DIR}/demo/gmc_real_frames.json)

add_executable(botsort_bench bench/botsort_bench.cpp)
target_link_libraries(botsort_bench PRIVATE botsort)
