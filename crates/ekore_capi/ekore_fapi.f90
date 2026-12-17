! Fortran 2008 interface to the space-like towers in ekore_capi.h.
! Results keep the C row-major order. The incoming flavor varies fastest.
module ekore_capi
  use, intrinsic :: iso_c_binding
  implicit none
  private

  integer, parameter, public :: ekore_ok = 0, ekore_bad_argument = 1, ekore_empty_cache = 2, ekore_no_memory = 3
  integer, parameter, public :: max_order_qcd = 4, max_order_qed = 2
  integer, parameter, public :: pid_nsp = 10101, pid_nsm = 10201, pid_nsv = 10200
  integer, parameter, public :: pid_nsp_u = 10102, pid_nsp_d = 10103, pid_nsm_u = 10202, pid_nsm_d = 10203

  ! C passes an array of structs. Convert the components explicitly so that
  ! a Fortran compiler never has to alias a complex number with a C struct.
  type, bind(C) :: complex_f64
    real(c_double) :: re, im
  end type
  ! Fail at compile time if a pair of C doubles differs in size from a complex.
  integer, parameter :: layout_check = 1 / merge(1, 0, &
      c_sizeof(complex_f64(0.0_c_double, 0.0_c_double)) == c_sizeof((0.0_c_double, 0.0_c_double)))

  ! The largest result has a 4 by 4 matrix for each pair of QCD and QED
  ! powers, including zero. Only the prefix requested by the C API is used.
  integer, parameter :: max_length = 4 * 4 * (max_order_qcd + 1) * (max_order_qed + 1)

  ! Each handle owns one Rust cache. Store its moment so ordinary assignment
  ! can construct an independent owner instead of copying a C address.
  type, public :: ekore_cache_t
    private
    type(c_ptr) :: ptr = c_null_ptr
    type(complex_f64) :: n
  contains
    procedure, private :: set_point, copy_cache
    generic, public :: assignment(=) => set_point, copy_cache
  end type

  public :: ekore_cache_new, ekore_cache_delete
  public :: ad_us_gamma_ns_qcd
  public :: ad_us_gamma_singlet_qcd
  public :: ad_us_gamma_ns_qed
  public :: ad_us_gamma_singlet_qed
  public :: ad_us_gamma_valence_qed
  public :: ad_ps_gamma_ns_qcd
  public :: ad_ps_gamma_singlet_qcd
  public :: ome_us_A_singlet
  public :: ome_us_A_non_singlet

  ! Private declarations mirror the C header. Scalars and the opaque
  ! handle are passed by value, arrays by address. The supported PIDs and
  ! flavor counts fit in the signed ISO C kinds of the same width.
  interface
    function c_new(re, im) bind(C, name="cache_new") result(ptr)
      import c_ptr, c_double
      real(c_double), value :: re, im
      type(c_ptr) :: ptr
    end function
    subroutine c_delete(ptr) bind(C, name="cache_delete")
      import c_ptr
      type(c_ptr), value :: ptr
    end subroutine

    function ad_us_gamma_ns_qcd_len(qcd) bind(C, name="ad_us_gamma_ns_qcd_result_len") result(length)
      import c_size_t
      integer(c_size_t), value :: qcd
      integer(c_size_t) :: length
    end function
    subroutine c_ad_us_gamma_ns_qcd(qcd, mode, ptr, nf, variation, out) &
        bind(C, name="ad_us_gamma_ns_qcd")
      import c_size_t, c_ptr, c_int8_t, c_int16_t, complex_f64
      integer(c_size_t), value :: qcd
      integer(c_int16_t), value :: mode
      type(c_ptr), value :: ptr
      integer(c_int8_t), value :: nf
      integer(c_int8_t), intent(in) :: variation(3)
      type(complex_f64), intent(inout) :: out(*)
    end subroutine

    function ad_us_gamma_singlet_qcd_len(qcd) bind(C, name="ad_us_gamma_singlet_qcd_result_len") result(length)
      import c_size_t
      integer(c_size_t), value :: qcd
      integer(c_size_t) :: length
    end function
    subroutine c_ad_us_gamma_singlet_qcd(qcd, ptr, nf, variation, out) &
        bind(C, name="ad_us_gamma_singlet_qcd")
      import c_size_t, c_ptr, c_int8_t, complex_f64
      integer(c_size_t), value :: qcd
      type(c_ptr), value :: ptr
      integer(c_int8_t), value :: nf
      integer(c_int8_t), intent(in) :: variation(4)
      type(complex_f64), intent(inout) :: out(*)
    end subroutine

    function ad_us_gamma_ns_qed_len(qcd, qed) bind(C, name="ad_us_gamma_ns_qed_result_len") result(length)
      import c_size_t
      integer(c_size_t), value :: qcd, qed
      integer(c_size_t) :: length
    end function
    subroutine c_ad_us_gamma_ns_qed(qcd, qed, mode, ptr, nf, variation, out) &
        bind(C, name="ad_us_gamma_ns_qed")
      import c_size_t, c_ptr, c_int8_t, c_int16_t, complex_f64
      integer(c_size_t), value :: qcd, qed
      integer(c_int16_t), value :: mode
      type(c_ptr), value :: ptr
      integer(c_int8_t), value :: nf
      integer(c_int8_t), intent(in) :: variation(3)
      type(complex_f64), intent(inout) :: out(*)
    end subroutine

    function ad_us_gamma_singlet_qed_len(qcd, qed) bind(C, name="ad_us_gamma_singlet_qed_result_len") result(length)
      import c_size_t
      integer(c_size_t), value :: qcd, qed
      integer(c_size_t) :: length
    end function
    subroutine c_ad_us_gamma_singlet_qed(qcd, qed, ptr, nf, variation, out) &
        bind(C, name="ad_us_gamma_singlet_qed")
      import c_size_t, c_ptr, c_int8_t, complex_f64
      integer(c_size_t), value :: qcd, qed
      type(c_ptr), value :: ptr
      integer(c_int8_t), value :: nf
      integer(c_int8_t), intent(in) :: variation(7)
      type(complex_f64), intent(inout) :: out(*)
    end subroutine

    function ad_us_gamma_valence_qed_len(qcd, qed) bind(C, name="ad_us_gamma_valence_qed_result_len") result(length)
      import c_size_t
      integer(c_size_t), value :: qcd, qed
      integer(c_size_t) :: length
    end function
    subroutine c_ad_us_gamma_valence_qed(qcd, qed, ptr, nf, variation, out) &
        bind(C, name="ad_us_gamma_valence_qed")
      import c_size_t, c_ptr, c_int8_t, complex_f64
      integer(c_size_t), value :: qcd, qed
      type(c_ptr), value :: ptr
      integer(c_int8_t), value :: nf
      integer(c_int8_t), intent(in) :: variation(3)
      type(complex_f64), intent(inout) :: out(*)
    end subroutine

    function ad_ps_gamma_ns_qcd_len(qcd) bind(C, name="ad_ps_gamma_ns_qcd_result_len") result(length)
      import c_size_t
      integer(c_size_t), value :: qcd
      integer(c_size_t) :: length
    end function
    subroutine c_ad_ps_gamma_ns_qcd(qcd, mode, ptr, nf, out) &
        bind(C, name="ad_ps_gamma_ns_qcd")
      import c_size_t, c_ptr, c_int8_t, c_int16_t, complex_f64
      integer(c_size_t), value :: qcd
      integer(c_int16_t), value :: mode
      type(c_ptr), value :: ptr
      integer(c_int8_t), value :: nf
      type(complex_f64), intent(inout) :: out(*)
    end subroutine

    function ad_ps_gamma_singlet_qcd_len(qcd) bind(C, name="ad_ps_gamma_singlet_qcd_result_len") result(length)
      import c_size_t
      integer(c_size_t), value :: qcd
      integer(c_size_t) :: length
    end function
    subroutine c_ad_ps_gamma_singlet_qcd(qcd, ptr, nf, out) &
        bind(C, name="ad_ps_gamma_singlet_qcd")
      import c_size_t, c_ptr, c_int8_t, complex_f64
      integer(c_size_t), value :: qcd
      type(c_ptr), value :: ptr
      integer(c_int8_t), value :: nf
      type(complex_f64), intent(inout) :: out(*)
    end subroutine

    function ome_us_A_singlet_len(qcd) bind(C, name="ome_us_A_singlet_result_len") result(length)
      import c_size_t
      integer(c_size_t), value :: qcd
      integer(c_size_t) :: length
    end function
    subroutine c_ome_us_A_singlet(qcd, ptr, nf, log_ratio, out) &
        bind(C, name="ome_us_A_singlet")
      import c_size_t, c_ptr, c_int8_t, c_double, complex_f64
      integer(c_size_t), value :: qcd
      type(c_ptr), value :: ptr
      integer(c_int8_t), value :: nf
      real(c_double), value :: log_ratio
      type(complex_f64), intent(inout) :: out(*)
    end subroutine

    function ome_us_A_non_singlet_len(qcd) bind(C, name="ome_us_A_non_singlet_result_len") result(length)
      import c_size_t
      integer(c_size_t), value :: qcd
      integer(c_size_t) :: length
    end function
    subroutine c_ome_us_A_non_singlet(qcd, ptr, nf, log_ratio, out) &
        bind(C, name="ome_us_A_non_singlet")
      import c_size_t, c_ptr, c_int8_t, c_double, complex_f64
      integer(c_size_t), value :: qcd
      type(c_ptr), value :: ptr
      integer(c_int8_t), value :: nf
      real(c_double), value :: log_ratio
      type(complex_f64), intent(inout) :: out(*)
    end subroutine
  end interface

contains

  ! Assignment creates the owner in place. The constructor temporary has no C resources.
  pure function ekore_cache_new(n_re, n_im) result(point)
    real(c_double), intent(in) :: n_re, n_im
    type(complex_f64) :: point
    point = complex_f64(n_re, n_im)
  end function

  impure elemental subroutine set_point(cache, point)
    class(ekore_cache_t), intent(inout) :: cache
    type(complex_f64), intent(in) :: point
    call ekore_cache_delete(cache)
    cache%n = point
    cache%ptr = c_new(point%re, point%im)
  end subroutine

  impure elemental subroutine copy_cache(cache, source)
    class(ekore_cache_t), intent(inout) :: cache
    type(ekore_cache_t), intent(in) :: source
    if (c_associated(cache%ptr, source%ptr)) return
    if (c_associated(source%ptr)) then
      call set_point(cache, source%n)
    else
      call ekore_cache_delete(cache)
    end if
  end subroutine

  ! Explicit release is required before leaving scope. cache_delete accepts
  ! a null handle, so deleting an empty or already released cache is safe.
  impure elemental subroutine ekore_cache_delete(cache)
    type(ekore_cache_t), intent(inout) :: cache
    call c_delete(cache%ptr)
    cache%ptr = c_null_ptr
  end subroutine

  ! The C pair is converted element by element, preserving the flat index.
  pure elemental function as_complex(z)
    type(complex_f64), intent(in) :: z
    complex(c_double_complex) :: as_complex
    as_complex = cmplx(z%re, z%im, kind=c_double_complex)
  end function

  ! A zero length signals an unsupported order or an empty pure-QCD tower.
  ! Mixed towers include both zero powers and always have at least one entry.
  ! On error the allocatable intent(out) result stays unallocated.
  subroutine prepare(cache, nf, length, raw, out, stat, var, variation)
    type(ekore_cache_t), intent(in) :: cache
    integer, intent(in) :: nf
    integer(c_size_t), intent(in) :: length
    type(complex_f64), intent(out) :: raw(max_length)
    complex(c_double_complex), allocatable, intent(out) :: out(:)
    integer, intent(out) :: stat
    integer(c_int8_t), optional, intent(out) :: var(:)
    integer(c_int8_t), optional, intent(in) :: variation(:)

    stat = ekore_empty_cache
    if (.not. c_associated(cache%ptr)) return
    stat = ekore_bad_argument
    if (length == 0 .or. length > max_length .or. nf < 1 .or. nf > 6) return

    ! The C functions read a fixed number of N3LO variations even at LO.
    ! Zero selects the central prediction in each channel.
    if (present(var)) then
      var = 0
      if (present(variation)) then
        if (size(variation) /= size(var)) return
        var = variation
      end if
    end if

    ! Rust borrows these entries as an initialized mutable slice.
    raw(:length) = complex_f64(0.0_c_double, 0.0_c_double)
    allocate(out(length), stat=stat)
    if (stat /= 0) stat = ekore_no_memory
  end subroutine

  ! Unpolarized QCD non-singlet. Only the three QCD modes are defined.
  subroutine ad_us_gamma_ns_qcd(qcd, mode, cache, nf, out, stat, variation)
    integer, intent(in) :: qcd, nf, mode
    type(ekore_cache_t), intent(inout) :: cache
    complex(c_double_complex), allocatable, intent(out) :: out(:)
    integer, intent(out) :: stat
    integer(c_int8_t), optional, intent(in) :: variation(:)
    integer(c_int8_t) :: var(3)
    type(complex_f64) :: raw(max_length)
    integer(c_size_t) :: length

    length = ad_us_gamma_ns_qcd_len(int(qcd, c_size_t))
    stat = ekore_bad_argument
    if (.not. any(mode == [pid_nsp, pid_nsm, pid_nsv])) return
    call prepare(cache, nf, length, raw, out, stat, var, variation)
    if (stat /= ekore_ok) return
    call c_ad_us_gamma_ns_qcd(int(qcd, c_size_t), int(mode, c_int16_t), &
        cache%ptr, int(nf, c_int8_t), var, raw)
    out(:) = as_complex(raw(:length))
  end subroutine

  ! Unpolarized 2 by 2 singlet. The N3LO fits cover only nf = 3, 4, 5.
  subroutine ad_us_gamma_singlet_qcd(qcd, cache, nf, out, stat, variation)
    integer, intent(in) :: qcd, nf
    type(ekore_cache_t), intent(inout) :: cache
    complex(c_double_complex), allocatable, intent(out) :: out(:)
    integer, intent(out) :: stat
    integer(c_int8_t), optional, intent(in) :: variation(:)
    integer(c_int8_t) :: var(4)
    type(complex_f64) :: raw(max_length)
    integer(c_size_t) :: length

    length = ad_us_gamma_singlet_qcd_len(int(qcd, c_size_t))
    stat = ekore_bad_argument
    if (qcd == 4 .and. (nf < 3 .or. nf > 5)) return
    call prepare(cache, nf, length, raw, out, stat, var, variation)
    if (stat /= ekore_ok) return
    call c_ad_us_gamma_singlet_qcd(int(qcd, c_size_t), &
        cache%ptr, int(nf, c_int8_t), var, raw)
    out(:) = as_complex(raw(:length))
  end subroutine

  ! The QED charge factor requires an up- or down-type non-singlet PID.
  subroutine ad_us_gamma_ns_qed(qcd, qed, mode, cache, nf, out, stat, variation)
    integer, intent(in) :: qcd, qed, nf, mode
    type(ekore_cache_t), intent(inout) :: cache
    complex(c_double_complex), allocatable, intent(out) :: out(:)
    integer, intent(out) :: stat
    integer(c_int8_t), optional, intent(in) :: variation(:)
    integer(c_int8_t) :: var(3)
    type(complex_f64) :: raw(max_length)
    integer(c_size_t) :: length

    length = ad_us_gamma_ns_qed_len(int(qcd, c_size_t), int(qed, c_size_t))
    stat = ekore_bad_argument
    if (.not. any(mode == [pid_nsp_u, pid_nsp_d, pid_nsm_u, pid_nsm_d])) return
    call prepare(cache, nf, length, raw, out, stat, var, variation)
    if (stat /= ekore_ok) return
    call c_ad_us_gamma_ns_qed(int(qcd, c_size_t), int(qed, c_size_t), int(mode, c_int16_t), &
        cache%ptr, int(nf, c_int8_t), var, raw)
    out(:) = as_complex(raw(:length))
  end subroutine

  ! The mixed 4 by 4 singlet uses the same N3LO fits as pure QCD.
  subroutine ad_us_gamma_singlet_qed(qcd, qed, cache, nf, out, stat, variation)
    integer, intent(in) :: qcd, qed, nf
    type(ekore_cache_t), intent(inout) :: cache
    complex(c_double_complex), allocatable, intent(out) :: out(:)
    integer, intent(out) :: stat
    integer(c_int8_t), optional, intent(in) :: variation(:)
    integer(c_int8_t) :: var(7)
    type(complex_f64) :: raw(max_length)
    integer(c_size_t) :: length

    length = ad_us_gamma_singlet_qed_len(int(qcd, c_size_t), int(qed, c_size_t))
    stat = ekore_bad_argument
    if (qcd == 4 .and. (nf < 3 .or. nf > 5)) return
    call prepare(cache, nf, length, raw, out, stat, var, variation)
    if (stat /= ekore_ok) return
    call c_ad_us_gamma_singlet_qed(int(qcd, c_size_t), int(qed, c_size_t), &
        cache%ptr, int(nf, c_int8_t), var, raw)
    out(:) = as_complex(raw(:length))
  end subroutine

  ! Mixed 2 by 2 valence matrices, with the QED power varying fastest.
  subroutine ad_us_gamma_valence_qed(qcd, qed, cache, nf, out, stat, variation)
    integer, intent(in) :: qcd, qed, nf
    type(ekore_cache_t), intent(inout) :: cache
    complex(c_double_complex), allocatable, intent(out) :: out(:)
    integer, intent(out) :: stat
    integer(c_int8_t), optional, intent(in) :: variation(:)
    integer(c_int8_t) :: var(3)
    type(complex_f64) :: raw(max_length)
    integer(c_size_t) :: length

    length = ad_us_gamma_valence_qed_len(int(qcd, c_size_t), int(qed, c_size_t))
    call prepare(cache, nf, length, raw, out, stat, var, variation)
    if (stat /= ekore_ok) return
    call c_ad_us_gamma_valence_qed(int(qcd, c_size_t), int(qed, c_size_t), &
        cache%ptr, int(nf, c_int8_t), var, raw)
    out(:) = as_complex(raw(:length))
  end subroutine

  ! Polarized non-singlet with the same mode convention as unpolarized QCD.
  subroutine ad_ps_gamma_ns_qcd(qcd, mode, cache, nf, out, stat)
    integer, intent(in) :: qcd, nf, mode
    type(ekore_cache_t), intent(inout) :: cache
    complex(c_double_complex), allocatable, intent(out) :: out(:)
    integer, intent(out) :: stat
    type(complex_f64) :: raw(max_length)
    integer(c_size_t) :: length

    length = ad_ps_gamma_ns_qcd_len(int(qcd, c_size_t))
    stat = ekore_bad_argument
    if (.not. any(mode == [pid_nsp, pid_nsm, pid_nsv])) return
    call prepare(cache, nf, length, raw, out, stat)
    if (stat /= ekore_ok) return
    call c_ad_ps_gamma_ns_qcd(int(qcd, c_size_t), int(mode, c_int16_t), &
        cache%ptr, int(nf, c_int8_t), raw)
    out(:) = as_complex(raw(:length))
  end subroutine

  ! Polarized 2 by 2 singlet matrices through LO or NLO.
  subroutine ad_ps_gamma_singlet_qcd(qcd, cache, nf, out, stat)
    integer, intent(in) :: qcd, nf
    type(ekore_cache_t), intent(inout) :: cache
    complex(c_double_complex), allocatable, intent(out) :: out(:)
    integer, intent(out) :: stat
    type(complex_f64) :: raw(max_length)
    integer(c_size_t) :: length

    length = ad_ps_gamma_singlet_qcd_len(int(qcd, c_size_t))
    call prepare(cache, nf, length, raw, out, stat)
    if (stat /= ekore_ok) return
    call c_ad_ps_gamma_singlet_qcd(int(qcd, c_size_t), &
        cache%ptr, int(nf, c_int8_t), raw)
    out(:) = as_complex(raw(:length))
  end subroutine

  ! Singlet matching (3 by 3) at log_ratio = ln(mu_F^2 / m^2).
  subroutine ome_us_A_singlet(qcd, cache, nf, log_ratio, out, stat)
    integer, intent(in) :: qcd, nf
    type(ekore_cache_t), intent(inout) :: cache
    real(c_double), intent(in) :: log_ratio
    complex(c_double_complex), allocatable, intent(out) :: out(:)
    integer, intent(out) :: stat
    type(complex_f64) :: raw(max_length)
    integer(c_size_t) :: length

    length = ome_us_A_singlet_len(int(qcd, c_size_t))
    call prepare(cache, nf, length, raw, out, stat)
    if (stat /= ekore_ok) return
    call c_ome_us_A_singlet(int(qcd, c_size_t), &
        cache%ptr, int(nf, c_int8_t), log_ratio, raw)
    out(:) = as_complex(raw(:length))
  end subroutine

  ! Non-singlet matching (2 by 2) at the same scale convention.
  subroutine ome_us_A_non_singlet(qcd, cache, nf, log_ratio, out, stat)
    integer, intent(in) :: qcd, nf
    type(ekore_cache_t), intent(inout) :: cache
    real(c_double), intent(in) :: log_ratio
    complex(c_double_complex), allocatable, intent(out) :: out(:)
    integer, intent(out) :: stat
    type(complex_f64) :: raw(max_length)
    integer(c_size_t) :: length

    length = ome_us_A_non_singlet_len(int(qcd, c_size_t))
    call prepare(cache, nf, length, raw, out, stat)
    if (stat /= ekore_ok) return
    call c_ome_us_A_non_singlet(int(qcd, c_size_t), &
        cache%ptr, int(nf, c_int8_t), log_ratio, raw)
    out(:) = as_complex(raw(:length))
  end subroutine
end module ekore_capi
