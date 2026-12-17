program test_physics
  use, intrinsic :: iso_c_binding
  use ekore_capi
  implicit none
  type(ekore_cache_t) :: cache
  complex(c_double_complex), allocatable :: a(:)
  integer :: stat

  ! First moments of the non-singlets. The two-loop tolerances match the C tests.
  cache = ekore_cache_new(1d0, 0d0)
  call ad_us_gamma_ns_qcd(2, pid_nsm, cache, 3, a, stat)
  if (stat /= ekore_ok) error stop "ad_us_gamma_ns_qcd"
  if (.not. (abs(a(2)) <= 2d-6)) error stop "QCD non-singlet"
  call ad_us_gamma_ns_qed(1, 1, pid_nsm_u, cache, 3, a, stat)
  if (stat /= ekore_ok) error stop "ad_us_gamma_ns_qed"
  if (.not. (abs(a(4)) <= 1d-5)) error stop "mixed non-singlet"
  call ome_us_A_non_singlet(2, cache, 3, 0d0, a, stat)
  if (stat /= ekore_ok) error stop "ome_us_A_non_singlet"
  if (.not. (abs(a(5)) <= 1d-14)) error stop "non-singlet matching"
  call ad_ps_gamma_ns_qcd(2, pid_nsp, cache, 3, a, stat)
  if (stat /= ekore_ok) error stop "ad_ps_gamma_ns_qcd"
  if (.not. (abs(a(2)) <= 2d-6)) error stop "axial current"
  call ad_ps_gamma_singlet_qcd(1, cache, 3, a, stat)
  if (stat /= ekore_ok) error stop "ad_ps_gamma_singlet_qcd"
  if (.not. (abs(a(2)) <= 1d-12)) error stop "helicity"

  ! At N=2, sum each incoming gluon column using the C row-major stride.
  cache = ekore_cache_new(2d0, 0d0)
  call ad_us_gamma_singlet_qcd(1, cache, 3, a, stat)
  if (stat /= ekore_ok) error stop "ad_us_gamma_singlet_qcd"
  if (.not. (abs(a(2) + a(4)) <= 1d-12)) error stop "gluon momentum"
  call ome_us_A_singlet(1, cache, 3, 3d0, a, stat)
  if (stat /= ekore_ok) error stop "ome_us_A_singlet"
  if (.not. (abs(a(7) - 2d0) <= 1d-12)) error stop "heavy-gluon matching"
  if (.not. (abs(sum(a(1:9:3))) <= 1d-12)) error stop "matching momentum"

  ! The pure QED matrix follows the zero-order block (16 or 4 elements).
  call ad_us_gamma_singlet_qed(0, 1, cache, 3, a, stat)
  if (stat /= ekore_ok) error stop "ad_us_gamma_singlet_qed"
  if (.not. (abs(a(16+6) + a(16+10)) <= 1d-12)) error stop "photon momentum"
  call ad_us_gamma_valence_qed(0, 1, cache, 3, a, stat)
  if (stat /= ekore_ok) error stop "ad_us_gamma_valence_qed"
  if (.not. (abs(a(4+1) - 16d0/27) <= 1d-12)) error stop "QED valence"

  ! The LO gluon-quark entry at N=i also tests the imaginary part across the ABI.
  cache = ekore_cache_new(0d0, 1d0)
  call ad_us_gamma_singlet_qcd(1, cache, 3, a, stat)
  if (stat /= ekore_ok) error stop "ad_us_gamma_singlet_qcd"
  if (.not. (abs(a(3) - (4d0,-4d0)/3) <= 1d-12)) error stop "complex gluon-quark"
  call ekore_cache_delete(cache)
  deallocate(a)
end program test_physics
