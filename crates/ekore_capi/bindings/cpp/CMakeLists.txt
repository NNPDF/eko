cmake_minimum_required(VERSION 3.16)
project(ekore_cpp LANGUAGES CXX)

find_package(PkgConfig REQUIRED)
pkg_check_modules(EKORE_CAPI REQUIRED IMPORTED_TARGET ekore_capi)
add_library(ekore_cpp INTERFACE)
target_link_libraries(ekore_cpp INTERFACE PkgConfig::EKORE_CAPI)
target_compile_features(ekore_cpp INTERFACE cxx_std_17)
target_include_directories(ekore_cpp INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}")
