cmake_minimum_required(VERSION 3.16)
project(ecg_realtime CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_executable(check_filter check_filter.cpp)

find_path(ORT_INCLUDE onnxruntime_cxx_api.h
          PATH_SUFFIXES onnxruntime onnxruntime/core/session REQUIRED)
find_library(ORT_LIB onnxruntime REQUIRED)

add_executable(check_model check_model.cpp)
target_include_directories(check_model PRIVATE ${ORT_INCLUDE})
target_link_libraries(check_model PRIVATE ${ORT_LIB})

# Windows ships its own older onnxruntime.dll, so keep the right one next to the program
if(WIN32)
  find_file(ORT_DLL onnxruntime.dll REQUIRED)
  add_custom_command(TARGET check_model POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${ORT_DLL} $<TARGET_FILE_DIR:check_model>)
endif()

add_executable(check_detector check_detector.cpp)

find_package(Threads REQUIRED)
add_executable(ecg_live ecg_live.cpp)
target_include_directories(ecg_live PRIVATE ${ORT_INCLUDE})
target_link_libraries(ecg_live PRIVATE ${ORT_LIB} Threads::Threads)

add_executable(benchmark benchmark.cpp)
target_include_directories(benchmark PRIVATE ${ORT_INCLUDE})
target_link_libraries(benchmark PRIVATE ${ORT_LIB})
