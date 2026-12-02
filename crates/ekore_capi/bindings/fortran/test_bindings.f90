program test_bindings
  use, intrinsic :: iso_c_binding
  use ekore_capi
  implicit none
  type(ekore_cache_t) :: cache
  complex(c_double_complex), allocatable :: out(:)
  complex(c_double_complex) :: ref
  real(c_double) :: re, im
  character(512) :: path, line
  character(40) :: sector
  integer :: unit, nf, qcd, qed, mode, length, stat, i, cases
  integer(c_int8_t), parameter :: v3(3) = [integer(c_int8_t) :: 1, 2, 0]
  integer(c_int8_t), parameter :: v4(4) = [integer(c_int8_t) :: 2, 0, 1, 2], v7(7) = [v4, v3]

  call edges()
  call get_command_argument(1, path, status=stat)
  if (stat /= 0) error stop "expected fixture path"
  open(newunit=unit, file=path, status="old", action="read")
  cases = 0
  do
    read(unit, '(A)') line
    if (line == 'end') exit
    read(line, *) sector, re, im, nf, qcd, qed, mode, length
    cache = ekore_cache_new(re, im)
    select case (sector)
    case ("ad_us_gamma_ns_qcd")
      call ad_us_gamma_ns_qcd(qcd, mode, cache, nf, out, stat, v3)
    case ("ad_us_gamma_singlet_qcd")
      call ad_us_gamma_singlet_qcd(qcd, cache, nf, out, stat, v4)
    case ("ad_us_gamma_ns_qed")
      call ad_us_gamma_ns_qed(qcd, qed, mode, cache, nf, out, stat, v3)
    case ("ad_us_gamma_singlet_qed")
      call ad_us_gamma_singlet_qed(qcd, qed, cache, nf, out, stat, v7)
    case ("ad_us_gamma_valence_qed")
      call ad_us_gamma_valence_qed(qcd, qed, cache, nf, out, stat, v3)
    case ("ad_ps_gamma_ns_qcd")
      call ad_ps_gamma_ns_qcd(qcd, mode, cache, nf, out, stat)
    case ("ad_ps_gamma_singlet_qcd")
      call ad_ps_gamma_singlet_qcd(qcd, cache, nf, out, stat)
    case ("ome_us_A_singlet")
      call ome_us_A_singlet(qcd, cache, nf, 0.75_c_double, out, stat)
    case ("ome_us_A_non_singlet")
      call ome_us_A_non_singlet(qcd, cache, nf, 0.75_c_double, out, stat)
    case default
      error stop "unknown sector"
    end select
    if (stat /= ekore_ok) then
      print *, trim(line), " status ", stat
      error stop 1
    end if
    if (size(out) /= length) error stop "wrong output length"
    do i = 1, length
      read(unit, *) re, im
      ref = cmplx(re, im, kind=c_double_complex)
      if (.not. (abs(out(i) - ref) <= 1e-14_c_double * abs(ref))) then
        print *, trim(line), " index ", i, " expected ", ref, " got ", out(i)
        error stop 1
      end if
    end do
    cases = cases + 1
  end do
  close(unit)
  call ekore_cache_delete(cache)
  deallocate(out)
  if (cases /= 1404) error stop "incomplete fixture"
  print *, cases, " cases passed"

contains
  subroutine edges()
    type(ekore_cache_t) :: a, b
    call ome_us_A_singlet(1, a, 3, 0d0, out, stat)
    if (stat /= ekore_empty_cache .or. allocated(out)) error stop "empty cache"
    a = ekore_cache_new(2.3d0, 1.7d0)
    b = a
    call ekore_cache_delete(a)
    call ekore_cache_delete(a)
    call ad_ps_gamma_singlet_qcd(1, b, 3, out, stat)
    if (stat /= ekore_ok) error stop "independent copy"
    call ad_ps_gamma_singlet_qcd(3, b, 3, out, stat)
    if (stat /= ekore_bad_argument .or. allocated(out)) error stop "polarized order"
    call ad_us_gamma_singlet_qcd(0, b, 3, out, stat)
    if (stat /= ekore_bad_argument) error stop "empty QCD tower"
    call ad_us_gamma_singlet_qcd(4, b, 6, out, stat)
    if (stat /= ekore_bad_argument) error stop "N3LO nf"
    call ad_us_gamma_singlet_qed(4, 0, b, 6, out, stat)
    if (stat /= ekore_bad_argument) error stop "N3LO QED singlet nf"
    call ad_us_gamma_ns_qed(0, 0, pid_nsp, b, 3, out, stat)
    if (stat /= ekore_bad_argument) error stop "QED mode"
    call ad_ps_gamma_ns_qcd(1, pid_nsp_u, b, 3, out, stat)
    if (stat /= ekore_bad_argument) error stop "QCD mode"
    call ad_us_gamma_valence_qed(1, 3, b, 3, out, stat)
    if (stat /= ekore_bad_argument) error stop "QED order"
    call ad_us_gamma_valence_qed(1, 1, b, 3, out, stat, v4)
    if (stat /= ekore_bad_argument) error stop "variation length"
    call ome_us_A_non_singlet(-1, b, 3, 0d0, out, stat)
    if (stat /= ekore_bad_argument) error stop "negative matching order"
    call ekore_cache_delete(b)
  end subroutine
end program
