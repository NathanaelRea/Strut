from tuning.memory import FIBER_MEMCPY_MIN_ELEMENTS
from std.algorithm import vectorize
from std.collections import List
from std.sys import align_of, size_of

from std.memory import bitcast, unsafe_memcpy
from std.sys.defines import get_defined_string
from materials import UniMaterialDef
from materials.uniaxial.concrete01 import _concrete01_reload
from materials.uniaxial.core import _abs, _sign
from .concrete_simd import (
    _concrete01_eval_simd_step,
    _concrete02_compr_envlp_precomputed_ec0_simd,
    _concrete02_compr_envlp_simd,
    _concrete02_eval_simd_step,
    _concrete02_tens_envlp_precomputed_simd,
    _concrete02_tens_envlp_simd,
)
from .steel02_simd import _simd_abs_float64, _steel02_eval_simd_step
from solver.simd_contiguous import (
    FLOAT64_REDUCTION_WIDTH,
    copy_float64_contiguous_simd,
    load_float64_contiguous_simd,
    store_float64_contiguous_simd,
)


# Checked builds evaluate every cache hit so validation also exercises the
# original material updates and compares all force and tangent components.
comptime CHECK_FIBER_TRIAL_RESPONSE = get_defined_string["ASSERT", "none"]() != "none"


@always_inline
def fiber_same_bits(a: Float64, b: Float64) -> Bool:
    return bitcast[DType.uint64, 1](a) == bitcast[DType.uint64, 1](b)


struct FiberTrialResponse[Response: Defaultable & ImplicitlyCopyable & Deinitable, width: Int](
    ImplicitlyCopyable, Movable
):
    var valid: Bool
    var deformation: SIMD[DType.uint64, Self.width]
    var response: Self.Response

    def __init__(out self):
        self.valid = False
        self.deformation = 0
        self.response = Self.Response()

    def __init__(out self, deformation: SIMD[DType.float64, Self.width], response: Self.Response):
        self.valid = True
        self.deformation = bitcast[DType.uint64, Self.width](deformation)
        self.response = response

    @always_inline
    def matches(self, deformation: SIMD[DType.float64, Self.width]) -> Bool:
        return self.valid and all(
            self.deformation.eq(bitcast[DType.uint64, Self.width](deformation))
        )


@always_inline
def _fiber_padded_family_count(count: Int) -> Int:
    if count <= 0:
        return 0
    return (
        (count + FLOAT64_REDUCTION_WIDTH - 1) // FLOAT64_REDUCTION_WIDTH
    ) * FLOAT64_REDUCTION_WIDTH


# Preserve the original addition order while computing work increments in SIMD.
@always_inline
def _accumulate_fiber_family_work(
    var total: Float64,
    area: List[Float64],
    start: Int,
    count: Int,
    eps_c: List[Float64],
    eps_t: List[Float64],
    sig_c: List[Float64],
    sig_t: List[Float64],
) -> Float64:
    comptime width = FLOAT64_REDUCTION_WIDTH
    var areas = area.unsafe_ptr()
    var committed_eps = eps_c.unsafe_ptr()
    var trial_eps = eps_t.unsafe_ptr()
    var committed_sig = sig_c.unsafe_ptr()
    var trial_sig = sig_t.unsafe_ptr()
    for i in range(0, count, width):
        var slot = start + i
        var a = areas.unsafe_load[width=width, alignment=1](i)
        var ea = committed_eps.unsafe_load[width=width, alignment=1](slot)
        var eb = trial_eps.unsafe_load[width=width, alignment=1](slot)
        var sa = committed_sig.unsafe_load[width=width, alignment=1](slot)
        var sb = trial_sig.unsafe_load[width=width, alignment=1](slot)
        var increment = 0.5 * a * (sb + sa) * (eb - ea)
        comptime for lane in range(width):
            total += increment[lane]
    return total


@always_inline
def _fiber_copy_float64_range_simd[
    width: Int
](mut dst: List[Float64], dst_start: Int, src: List[Float64], src_start: Int, count: Int,):
    if count <= 0:
        return
    # Bulk committed/trial copies are disjoint. Keep the short section copies
    # inlined and use the platform's copy loop for long ranges.
    if count >= FIBER_MEMCPY_MIN_ELEMENTS:
        unsafe_memcpy(
            dest=dst.unsafe_ptr().unsafe_offset(dst_start),
            src=src.unsafe_ptr().unsafe_offset(src_start),
            count=count,
        )
        return
    if dst_start == 0 and src_start == 0:
        copy_float64_contiguous_simd[width](dst, src, count)
        return

    def copy_chunk[chunk: Int](i: Int) {imm, mut dst}:
        var value_vec = load_float64_contiguous_simd[chunk](src, src_start + i)
        store_float64_contiguous_simd[chunk](dst, dst_start + i, value_vec)

    vectorize[width](count, copy_chunk)


@always_inline
def _fiber_copy_int_range(
    mut dst: List[Int], dst_start: Int, src: List[Int], src_start: Int, count: Int
):
    for i in range(count):
        dst[dst_start + i] = src[src_start + i]


@always_inline
def load_int32_ptr_contiguous_simd[
    width: Int
](ptr: Pointer[Int32, _], start: Int) -> SIMD[DType.int32, width]:
    comptime alignment = align_of[SIMD[DType.int32, width]]()
    var byte_offset = start * size_of[Int32]()
    if (Int(ptr) + byte_offset) % alignment == 0:
        return ptr.unsafe_load[width=width, alignment=alignment](start)
    return ptr.unsafe_load[width=width, alignment=1](start)


@always_inline
def store_int32_ptr_contiguous_simd[
    width: Int
](ptr: MutPointer[Int32, _], start: Int, vec: SIMD[DType.int32, width]):
    comptime alignment = align_of[SIMD[DType.int32, width]]()
    var byte_offset = start * size_of[Int32]()
    if (Int(ptr) + byte_offset) % alignment == 0:
        ptr.unsafe_store[width=width, alignment=alignment](start, vec)
        return
    ptr.unsafe_store[width=width, alignment=1](start, vec)


@always_inline
def _fiber_copy_int32_range_simd[
    width: Int
](mut dst: List[Int32], dst_start: Int, src: List[Int32], src_start: Int, count: Int,):
    if count <= 0:
        return
    var dst_ptr = dst.unsafe_ptr()
    var src_ptr = src.unsafe_ptr()
    var dst_offset = dst_start
    var src_offset = src_start

    def copy_chunk[chunk: Int](i: Int) {imm}:
        var value_vec = load_int32_ptr_contiguous_simd[chunk](src_ptr, src_offset + i)
        store_int32_ptr_contiguous_simd[chunk](dst_ptr, dst_offset + i, value_vec)

    vectorize[width](count, copy_chunk)


@always_inline
def _steel01_eval_scalar(
    mat_def: UniMaterialDef,
    eps_p_c: Float64,
    alpha_c: Float64,
    eps: Float64,
) -> Tuple[Float64, Float64, Float64, Float64]:
    var Fy = mat_def.p0
    var E0 = mat_def.p1
    var b = mat_def.p2
    var H = (b * E0) / (1.0 - b)
    var sigma_trial = E0 * (eps - eps_p_c)
    var xi = sigma_trial - alpha_c
    var f = _abs(xi) - Fy
    if f <= 0.0:
        return (sigma_trial, E0, eps_p_c, alpha_c)
    var dg = f / (E0 + H)
    var sgn = _sign(xi)
    return (
        sigma_trial - E0 * dg * sgn,
        (E0 * H) / (E0 + H),
        eps_p_c + dg * sgn,
        alpha_c + H * dg * sgn,
    )


@always_inline
def _concrete01_eval_scalar(
    mat_def: UniMaterialDef,
    eps_c: Float64,
    sig_c: Float64,
    tangent_c: Float64,
    min_strain_c: Float64,
    end_strain_c: Float64,
    unload_slope_c: Float64,
    eps: Float64,
) -> Tuple[Float64, Float64, Float64, Float64, Float64]:
    var fpc = mat_def.p0
    var epsc0 = mat_def.p1
    var fpcu = mat_def.p2
    var epscu = mat_def.p3
    var d_strain = eps - eps_c
    if _abs(d_strain) < 2.220446049250313e-16:
        return (sig_c, tangent_c, min_strain_c, end_strain_c, unload_slope_c)
    var min_strain_t = min_strain_c
    var end_strain_t = end_strain_c
    var unload_slope_t = unload_slope_c
    if eps > 0.0:
        return (0.0, 0.0, min_strain_t, end_strain_t, unload_slope_t)
    var temp_stress = sig_c + unload_slope_t * eps - unload_slope_t * eps_c
    if eps <= eps_c:
        var reload = _concrete01_reload(
            fpc,
            epsc0,
            fpcu,
            epscu,
            eps,
            min_strain_t,
            end_strain_t,
            unload_slope_t,
        )
        var sig_t = reload.stress
        var tangent_t = reload.tangent
        if temp_stress > sig_t:
            sig_t = temp_stress
            tangent_t = unload_slope_t
        return (sig_t, tangent_t, min_strain_t, end_strain_t, unload_slope_t)
    if temp_stress <= 0.0:
        return (temp_stress, unload_slope_t, min_strain_t, end_strain_t, unload_slope_t)
    return (0.0, 0.0, min_strain_t, end_strain_t, unload_slope_t)


@always_inline
def _steel01_eval_simd_step[
    width: Int
](
    eps: SIMD[DType.float64, width],
    eps_p_c: SIMD[DType.float64, width],
    alpha_c: SIMD[DType.float64, width],
    fy: SIMD[DType.float64, width],
    e0: SIMD[DType.float64, width],
    h: SIMD[DType.float64, width],
    inv_e0_plus_h: SIMD[DType.float64, width],
    e_ep: SIMD[DType.float64, width],
) -> Tuple[
    SIMD[DType.float64, width],
    SIMD[DType.float64, width],
    SIMD[DType.float64, width],
    SIMD[DType.float64, width],
]:
    var sigma_trial = e0 * (eps - eps_p_c)
    var xi = sigma_trial - alpha_c
    var f = _simd_abs_float64[width](xi) - fy
    var yield_mask = f.gt(0.0)
    if all(~yield_mask):
        return (sigma_trial, e0, eps_p_c, alpha_c)
    var dg = f * inv_e0_plus_h
    var sgn = xi.lt(0.0).select(SIMD[DType.float64, width](-1.0), SIMD[DType.float64, width](1.0))
    var dgs = dg * sgn
    var sig_t = yield_mask.select(sigma_trial - e0 * dgs, sigma_trial)
    var tan_t = yield_mask.select(e_ep, e0)
    var eps_p_t = yield_mask.select(eps_p_c + dgs, eps_p_c)
    var alpha_t = yield_mask.select(alpha_c + h * dgs, alpha_c)
    return (sig_t, tan_t, eps_p_t, alpha_t)
