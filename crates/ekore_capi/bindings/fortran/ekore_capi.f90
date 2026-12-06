module ekore_capi
  use, intrinsic :: iso_c_binding
  implicit none
  private

  integer, parameter, public :: ekore_ok = 0, ekore_bad_argument = 1, ekore_empty_cache = 2, ekore_no_memory = 3
  integer, parameter, public :: max_order_qcd = 4, max_order_qed = 2
  integer, parameter, public :: pid_nsp = 10101, pid_nsm = 10201, pid_nsv = 10200
  integer, parameter, public :: pid_nsp_u = 10102, pid_nsp_d = 10103, pid_nsm_u = 10202, pid_nsm_d = 10203

  type, bind(C) :: complex_f64
    real(c_double) :: re, im
  end type
  ! A C struct of two doubles and a Fortran complex must occupy equal storage.
  integer, parameter :: layout_check = 1 / merge(1, 0, &
      c_sizeof(complex_f64(0.0_c_double, 0.0_c_double)) == c_sizeof((0.0_c_double, 0.0_c_double)))

  type :: mellin_point
    real(c_double) :: re, im
  end type

  type, public :: ekore_cache_t
    private
    type(c_ptr) :: ptr = c_null_ptr
    type(mellin_point) :: n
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
      type(complex_f64), intent(out) :: out(*)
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
      type(complex_f64), intent(out) :: out(*)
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
      type(complex_f64), intent(out) :: out(*)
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
      type(complex_f64), intent(out) :: out(*)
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
      type(complex_f64), intent(out) :: out(*)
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
      type(complex_f64), intent(out) :: out(*)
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
      type(complex_f64), intent(out) :: out(*)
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
      type(complex_f64), intent(out) :: out(*)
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
      type(complex_f64), intent(out) :: out(*)
    end subroutine
  end interface

contains

  ! Assignment creates the owner in place. The constructor temporary has no C resources.
  pure function ekore_cache_new(n_re, n_im) result(point)
    real(c_double), intent(in) :: n_re, n_im
    type(mellin_point) :: point
    point = mellin_point(n_re, n_im)
  end function

  impure elemental subroutine set_point(cache, point)
    class(ekore_cache_t), intent(inout) :: cache
    type(mellin_point), intent(in) :: point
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

  impure elemental subroutine ekore_cache_delete(cache)
    type(ekore_cache_t), intent(inout) :: cache
    call c_delete(cache%ptr)
    cache%ptr = c_null_ptr
  end subroutine

  subroutine prepare(cache, nf, length, raw, out, stat)
    type(ekore_cache_t), intent(in) :: cache
    integer, intent(in) :: nf
    integer(c_size_t), intent(in) :: length
    type(complex_f64), allocatable, intent(out) :: raw(:)
    complex(c_double_complex), allocatable, intent(out) :: out(:)
    integer, intent(out) :: stat
    integer :: alloc_stat
    if (.not. c_associated(cache%ptr)) then
      stat = ekore_empty_cache
    else if (length == 0 .or. nf < 1 .or. nf > 6) then
      stat = ekore_bad_argument
    else
      allocate(raw(length), stat=alloc_stat)
      if (alloc_stat == 0) allocate(out(length), stat=alloc_stat)
      stat = merge(ekore_ok, ekore_no_memory, alloc_stat == 0)
    end if
  end subroutine

  subroutine ad_us_gamma_ns_qcd(qcd, mode, cache, nf, out, stat, variation)
    integer, intent(in) :: qcd, nf, mode
    type(ekore_cache_t), intent(inout) :: cache
    complex(c_double_complex), allocatable, intent(out) :: out(:)
    integer, intent(out) :: stat
    integer(c_int8_t), optional, intent(in) :: variation(:)
    integer(c_int8_t) :: var(3)
    type(complex_f64), allocatable :: raw(:)
    integer(c_size_t) :: length

    length = ad_us_gamma_ns_qcd_len(int(qcd, c_size_t))
    stat = ekore_bad_argument
    if (.not. any(mode == [pid_nsp, pid_nsm, pid_nsv])) return
    var = 0
    if (present(variation)) then
      if (size(variation) /= size(var)) return
      var = variation
    end if
    call prepare(cache, nf, length, raw, out, stat)
    if (stat /= ekore_ok) return
    call c_ad_us_gamma_ns_qcd(int(qcd, c_size_t), int(mode, c_int16_t), &
        cache%ptr, int(nf, c_int8_t), var, raw)
    out(:) = cmplx(raw%re, raw%im, kind=c_double_complex)
  end subroutine

  subroutine ad_us_gamma_singlet_qcd(qcd, cache, nf, out, stat, variation)
    integer, intent(in) :: qcd, nf
    type(ekore_cache_t), intent(inout) :: cache
    complex(c_double_complex), allocatable, intent(out) :: out(:)
    integer, intent(out) :: stat
    integer(c_int8_t), optional, intent(in) :: variation(:)
    integer(c_int8_t) :: var(4)
    type(complex_f64), allocatable :: raw(:)
    integer(c_size_t) :: length

    length = ad_us_gamma_singlet_qcd_len(int(qcd, c_size_t))
    stat = ekore_bad_argument
    if (qcd == 4 .and. (nf < 3 .or. nf > 5)) return
    var = 0
    if (present(variation)) then
      if (size(variation) /= size(var)) return
      var = variation
    end if
    call prepare(cache, nf, length, raw, out, stat)
    if (stat /= ekore_ok) return
    call c_ad_us_gamma_singlet_qcd(int(qcd, c_size_t), &
        cache%ptr, int(nf, c_int8_t), var, raw)
    out(:) = cmplx(raw%re, raw%im, kind=c_double_complex)
  end subroutine

  subroutine ad_us_gamma_ns_qed(qcd, qed, mode, cache, nf, out, stat, variation)
    integer, intent(in) :: qcd, qed, nf, mode
    type(ekore_cache_t), intent(inout) :: cache
    complex(c_double_complex), allocatable, intent(out) :: out(:)
    integer, intent(out) :: stat
    integer(c_int8_t), optional, intent(in) :: variation(:)
    integer(c_int8_t) :: var(3)
    type(complex_f64), allocatable :: raw(:)
    integer(c_size_t) :: length

    length = ad_us_gamma_ns_qed_len(int(qcd, c_size_t), int(qed, c_size_t))
    stat = ekore_bad_argument
    if (.not. any(mode == [pid_nsp_u, pid_nsp_d, pid_nsm_u, pid_nsm_d])) return
    var = 0
    if (present(variation)) then
      if (size(variation) /= size(var)) return
      var = variation
    end if
    call prepare(cache, nf, length, raw, out, stat)
    if (stat /= ekore_ok) return
    call c_ad_us_gamma_ns_qed(int(qcd, c_size_t), int(qed, c_size_t), int(mode, c_int16_t), &
        cache%ptr, int(nf, c_int8_t), var, raw)
    out(:) = cmplx(raw%re, raw%im, kind=c_double_complex)
  end subroutine

  subroutine ad_us_gamma_singlet_qed(qcd, qed, cache, nf, out, stat, variation)
    integer, intent(in) :: qcd, qed, nf
    type(ekore_cache_t), intent(inout) :: cache
    complex(c_double_complex), allocatable, intent(out) :: out(:)
    integer, intent(out) :: stat
    integer(c_int8_t), optional, intent(in) :: variation(:)
    integer(c_int8_t) :: var(7)
    type(complex_f64), allocatable :: raw(:)
    integer(c_size_t) :: length

    length = ad_us_gamma_singlet_qed_len(int(qcd, c_size_t), int(qed, c_size_t))
    stat = ekore_bad_argument
    if (qcd == 4 .and. (nf < 3 .or. nf > 5)) return
    var = 0
    if (present(variation)) then
      if (size(variation) /= size(var)) return
      var = variation
    end if
    call prepare(cache, nf, length, raw, out, stat)
    if (stat /= ekore_ok) return
    call c_ad_us_gamma_singlet_qed(int(qcd, c_size_t), int(qed, c_size_t), &
        cache%ptr, int(nf, c_int8_t), var, raw)
    out(:) = cmplx(raw%re, raw%im, kind=c_double_complex)
  end subroutine

  subroutine ad_us_gamma_valence_qed(qcd, qed, cache, nf, out, stat, variation)
    integer, intent(in) :: qcd, qed, nf
    type(ekore_cache_t), intent(inout) :: cache
    complex(c_double_complex), allocatable, intent(out) :: out(:)
    integer, intent(out) :: stat
    integer(c_int8_t), optional, intent(in) :: variation(:)
    integer(c_int8_t) :: var(3)
    type(complex_f64), allocatable :: raw(:)
    integer(c_size_t) :: length

    length = ad_us_gamma_valence_qed_len(int(qcd, c_size_t), int(qed, c_size_t))
    stat = ekore_bad_argument
    var = 0
    if (present(variation)) then
      if (size(variation) /= size(var)) return
      var = variation
    end if
    call prepare(cache, nf, length, raw, out, stat)
    if (stat /= ekore_ok) return
    call c_ad_us_gamma_valence_qed(int(qcd, c_size_t), int(qed, c_size_t), &
        cache%ptr, int(nf, c_int8_t), var, raw)
    out(:) = cmplx(raw%re, raw%im, kind=c_double_complex)
  end subroutine

  subroutine ad_ps_gamma_ns_qcd(qcd, mode, cache, nf, out, stat)
    integer, intent(in) :: qcd, nf, mode
    type(ekore_cache_t), intent(inout) :: cache
    complex(c_double_complex), allocatable, intent(out) :: out(:)
    integer, intent(out) :: stat
    type(complex_f64), allocatable :: raw(:)
    integer(c_size_t) :: length

    length = ad_ps_gamma_ns_qcd_len(int(qcd, c_size_t))
    stat = ekore_bad_argument
    if (.not. any(mode == [pid_nsp, pid_nsm, pid_nsv])) return
    call prepare(cache, nf, length, raw, out, stat)
    if (stat /= ekore_ok) return
    call c_ad_ps_gamma_ns_qcd(int(qcd, c_size_t), int(mode, c_int16_t), &
        cache%ptr, int(nf, c_int8_t), raw)
    out(:) = cmplx(raw%re, raw%im, kind=c_double_complex)
  end subroutine

  subroutine ad_ps_gamma_singlet_qcd(qcd, cache, nf, out, stat)
    integer, intent(in) :: qcd, nf
    type(ekore_cache_t), intent(inout) :: cache
    complex(c_double_complex), allocatable, intent(out) :: out(:)
    integer, intent(out) :: stat
    type(complex_f64), allocatable :: raw(:)
    integer(c_size_t) :: length

    length = ad_ps_gamma_singlet_qcd_len(int(qcd, c_size_t))
    call prepare(cache, nf, length, raw, out, stat)
    if (stat /= ekore_ok) return
    call c_ad_ps_gamma_singlet_qcd(int(qcd, c_size_t), &
        cache%ptr, int(nf, c_int8_t), raw)
    out(:) = cmplx(raw%re, raw%im, kind=c_double_complex)
  end subroutine

  subroutine ome_us_A_singlet(qcd, cache, nf, log_ratio, out, stat)
    integer, intent(in) :: qcd, nf
    type(ekore_cache_t), intent(inout) :: cache
    real(c_double), intent(in) :: log_ratio
    complex(c_double_complex), allocatable, intent(out) :: out(:)
    integer, intent(out) :: stat
    type(complex_f64), allocatable :: raw(:)
    integer(c_size_t) :: length

    length = ome_us_A_singlet_len(int(qcd, c_size_t))
    call prepare(cache, nf, length, raw, out, stat)
    if (stat /= ekore_ok) return
    call c_ome_us_A_singlet(int(qcd, c_size_t), &
        cache%ptr, int(nf, c_int8_t), log_ratio, raw)
    out(:) = cmplx(raw%re, raw%im, kind=c_double_complex)
  end subroutine

  subroutine ome_us_A_non_singlet(qcd, cache, nf, log_ratio, out, stat)
    integer, intent(in) :: qcd, nf
    type(ekore_cache_t), intent(inout) :: cache
    real(c_double), intent(in) :: log_ratio
    complex(c_double_complex), allocatable, intent(out) :: out(:)
    integer, intent(out) :: stat
    type(complex_f64), allocatable :: raw(:)
    integer(c_size_t) :: length

    length = ome_us_A_non_singlet_len(int(qcd, c_size_t))
    call prepare(cache, nf, length, raw, out, stat)
    if (stat /= ekore_ok) return
    call c_ome_us_A_non_singlet(int(qcd, c_size_t), &
        cache%ptr, int(nf, c_int8_t), log_ratio, raw)
    out(:) = cmplx(raw%re, raw%im, kind=c_double_complex)
  end subroutine
end module ekore_capi
