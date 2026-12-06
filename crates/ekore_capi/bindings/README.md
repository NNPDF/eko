# C++ and Fortran bindings for ekore_capi

The bindings use the installed C library. From the repository root, with
`cargo-c`, CMake, pkg-config and both compilers on your path, run

```sh
prefix="$PWD/target/capi-install"
cargo cinstall -p ekore_capi --prefix="$prefix" --libdir="$prefix/lib"
export PKG_CONFIG_PATH="$prefix/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
cmake -S crates/ekore_capi/bindings -B build
cmake --build build
ctest --test-dir build --output-on-failure
valgrind --error-exitcode=1 --leak-check=full ./build/test_cpp build/reference.txt
```

CTest builds the Rust reference generator and writes `build/reference.txt`.
Both executables check every returned coefficient against the same file at
relative tolerance `1e-14`. A reference zero requires an exact zero. The
generator uses all supported order prefixes, all non-singlet modes, three
complex Mellin moments and three through six active flavors.

## C++17

In a CMake project with C++ enabled, use
`add_subdirectory(path/to/bindings/cpp ekore_cpp_build)` and
`target_link_libraries(my_target PRIVATE ekore_cpp)`. The target supplies
the header search paths, C++ standard and link dependency.

```cpp
#include <ekore_capi.hpp>

namespace api = ekore::capi;
api::Cache cache({2.3, 1.7});
auto tower = api::ad_us_gamma_singlet_qcd(2, cache, 4);
api::MatrixView matrix(tower, 2);
auto coefficient = matrix(1, 0, 1);  // second order, flavor out 0, flavor in 1
```

Each physics function has the same name and argument order as the C symbol
and returns a vector of complex doubles. Optional N3LO variations come last
as fixed-size arrays and default to the central values. The move-only cache
owns its Rust allocation. Using a moved-from cache or passing unsupported
parameters throws `std::invalid_argument`. Keep the result vector alive and
its dimensions fixed while using a view.

## Fortran 2008

In a CMake project with Fortran enabled, use
`add_subdirectory(path/to/bindings/fortran ekore_fortran_build)` and
`target_link_libraries(my_target PRIVATE ekore_fortran)`. The target exposes
the compiler-generated module and links the C library.

```fortran
program example
  use, intrinsic :: iso_c_binding
  use ekore_capi
  implicit none
  type(ekore_cache_t) :: cache
  complex(c_double_complex), allocatable :: tower(:)
  integer :: stat

  cache = ekore_cache_new(2.3_c_double, 1.7_c_double)
  call ad_us_gamma_singlet_qcd(2, cache, 4, tower, stat)
  if (stat /= ekore_ok) error stop "singlet calculation failed"
  print *, tower(6)  ! second order, flavor out 0, flavor in 1
  call ekore_cache_delete(cache)
end program
```

Use default integers for orders, flavors and mode. Each subroutine allocates
a flat complex output and sets `stat` to `ekore_ok`, `ekore_bad_argument`,
`ekore_empty_cache` or `ekore_no_memory`. An optional final rank-one
`integer(c_int8_t)` argument supplies the N3LO variations. Its length is 3
for non-singlet or valence, 4 for QCD singlet and 7 for QED singlet.

Ordinary cache assignment creates an independent cache for the same Mellin
moment. Call `ekore_cache_delete` on each owner before it leaves scope.
Deletion clears the handle and can be repeated. Fortran intrinsic copies
(such as `allocate(source=...)` or copying a containing derived type) bypass
defined assignment and must be avoided for live cache handles. Each parallel
worker should use its own cache in either language.

## Orders and indexing

| Tower | Order range | Flavor matrix |
| --- | --- | --- |
| `ad_us_gamma_ns_qcd`, `ad_us_gamma_singlet_qcd` | QCD 1–4 | scalar, 2×2 |
| `ad_us_gamma_ns_qed`, `ad_us_gamma_singlet_qed`, `ad_us_gamma_valence_qed` | QCD 0–4 × QED 0–2 | scalar, 4×4, 2×2 |
| `ad_ps_gamma_ns_qcd`, `ad_ps_gamma_singlet_qcd` | QCD 1–2 | scalar, 2×2 |
| `ome_us_A_singlet`, `ome_us_A_non_singlet` | matching order 1–2 | 3×3, 2×2 |

QCD non-singlets accept `PID_NSP`, `PID_NSM` and `PID_NSV`. QED
non-singlets take `PID_NSP_U`, `PID_NSP_D`, `PID_NSM_U` or `PID_NSM_D`.
At QCD order 4, the unpolarized singlet coefficients are available only for
three, four or five active flavors. This restriction also applies to the
singlet QCD × QED tower.

Results use the C ABI's row-major order. For matrix width `d`, the
zero-based offset is `(plane*d + flav_out)*d + flav_in`. In a QCD or OME
tower, `plane = coupling_power - 1`. In a mixed tower,
`plane = qcd_power*(order_qed + 1) + qed_power`. Add one to the offset
for a Fortran array index.
