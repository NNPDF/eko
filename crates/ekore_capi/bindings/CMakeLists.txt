cmake_minimum_required(VERSION 3.20)
project(ekore_bindings LANGUAGES CXX Fortran)

include(CTest)
add_subdirectory(cpp)
add_subdirectory(fortran)

if(BUILD_TESTING)
  find_program(CARGO cargo REQUIRED)
  set(reference "${CMAKE_CURRENT_BINARY_DIR}/reference.txt")
  add_test(NAME rust_reference COMMAND "${CARGO}" run --quiet --locked --release
    --manifest-path "${CMAKE_CURRENT_SOURCE_DIR}/../Cargo.toml"
    --example bindings_reference -- "${reference}")
  set_tests_properties(rust_reference PROPERTIES FIXTURES_SETUP reference)

  add_executable(test_cpp cpp/test_bindings.cpp)
  target_link_libraries(test_cpp PRIVATE ekore_cpp)
  add_executable(test_fortran fortran/test_bindings.f90)
  target_link_libraries(test_fortran PRIVATE ekore_fortran)
  foreach(lang cpp fortran)
    add_test(NAME parity_${lang} COMMAND test_${lang} "${reference}")
    set_tests_properties(parity_${lang} PROPERTIES FIXTURES_REQUIRED reference)
  endforeach()
endif()
