cmake_minimum_required(VERSION 3.16)
project(ekore_fortran LANGUAGES Fortran)

find_package(PkgConfig REQUIRED)
pkg_check_modules(EKORE_CAPI REQUIRED IMPORTED_TARGET ekore_capi)
add_library(ekore_fortran ekore_capi.f90)
target_link_libraries(ekore_fortran PUBLIC PkgConfig::EKORE_CAPI)
set_target_properties(ekore_fortran PROPERTIES
  Fortran_MODULE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/modules")
target_include_directories(ekore_fortran PUBLIC "${CMAKE_CURRENT_BINARY_DIR}/modules")
