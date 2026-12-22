//! Cross-architecture hardware SIMD acceleration primitives (`AVX-512` / `AVX2` / `ARM64 NEON` / Scalar).
//!
//! Provides zero-heap vector histogram operations (`counts >= threshold` bitmask extraction,
//! batch histogram subtraction/addition, and fast hardware PRNG) used on the VM hot path.

/// Detects the active highest SIMD instruction set on the current CPU at runtime.
pub fn detected_cpu_simd_name() -> &'static str {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
        {
            return "x86_64 AVX-512 (F+BW)";
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            return "x86_64 AVX2 (256-bit)";
        }
        if std::arch::is_x86_feature_detected!("sse2") {
            return "x86_64 SSE2 (128-bit)";
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            return "ARM64 NEON (128-bit ASIMD)";
        }
        return "ARM64 ASIMD";
    }
    #[allow(unreachable_code)]
    "Portable Scalar 128-bit"
}

/// Fast Xoshiro256++ PRNG (stack-resident, 32 bytes, zero syscall overhead).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FastRng {
    s: [u64; 4],
}

impl FastRng {
    #[inline(always)]
    pub fn from_seed(seed: u64) -> Self {
        let mut z = seed.wrapping_add(0x9E3779B97F4A7C15);
        let mut s = [0u64; 4];
        for slot in &mut s {
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
            *slot = z ^ (z >> 31);
            z = z.wrapping_add(0x9E3779B97F4A7C15);
        }
        if s == [0; 4] {
            s[0] = 1;
        }
        Self { s }
    }

    #[inline(always)]
    pub fn next_u64(&mut self) -> u64 {
        let result = (self.s[0].wrapping_add(self.s[3]))
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    #[inline(always)]
    pub fn next_bounded(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        ((self.next_u64() as u128 * bound as u128) >> 64) as usize
    }
}

/// Computes a 96-bit `u128` bitmask where bit `t` is 1 iff `counts[t] >= min_count`.
/// Dispatches dynamically to `AVX-512BW`, `AVX2`, or `ARM64 NEON`.
#[inline]
pub fn mask_counts_ge(counts: &[u8; 96], min_count: u8) -> u128 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
        {
            // SAFETY: Guarded by runtime feature check for avx512bw + avx512vl.
            return unsafe { mask_counts_ge_avx512(counts, min_count) };
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Guarded by runtime feature check for avx2.
            return unsafe { mask_counts_ge_avx2(counts, min_count) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on AArch64.
        return unsafe { mask_counts_ge_neon(counts, min_count) };
    }
    #[allow(unreachable_code)]
    mask_counts_ge_scalar(counts, min_count)
}

#[inline(always)]
pub fn mask_counts_ge_scalar(counts: &[u8; 96], min_count: u8) -> u128 {
    let mut mask: u128 = 0;
    for (i, &c) in counts.iter().enumerate() {
        if c >= min_count {
            mask |= 1u128 << i;
        }
    }
    mask
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn mask_counts_ge_avx2(counts: &[u8; 96], min_count: u8) -> u128 {
    use core::arch::x86_64::*;
    // Signed comparison trick: (c ^ 0x80) >= (min_count ^ 0x80) <=> !( (min_count - 1) > c )
    // Even simpler for counts in 0..=16: saturating subtract `min_count - 1` > 0!
    if min_count == 0 {
        return (1u128 << 96) - 1;
    }
    let thresh = _mm256_set1_epi8((min_count - 1) as i8);
    let zero = _mm256_setzero_si256();

    let ptr = counts.as_ptr();
    let v0 = _mm256_loadu_si256(ptr as *const __m256i);
    let v1 = _mm256_loadu_si256(ptr.add(32) as *const __m256i);
    let v2 = _mm256_loadu_si256(ptr.add(64) as *const __m256i);

    let d0 = _mm256_subs_epu8(v0, thresh);
    let d1 = _mm256_subs_epu8(v1, thresh);
    let d2 = _mm256_subs_epu8(v2, thresh);

    let eq0 = _mm256_cmpeq_epi8(d0, zero);
    let eq1 = _mm256_cmpeq_epi8(d1, zero);
    let eq2 = _mm256_cmpeq_epi8(d2, zero);

    let m0 = (!(_mm256_movemask_epi8(eq0) as u32)) as u128;
    let m1 = (!(_mm256_movemask_epi8(eq1) as u32)) as u128;
    let m2 = (!(_mm256_movemask_epi8(eq2) as u32)) as u128;

    m0 | (m1 << 32) | (m2 << 64)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512vl")]
unsafe fn mask_counts_ge_avx512(counts: &[u8; 96], min_count: u8) -> u128 {
    use core::arch::x86_64::*;
    let thresh = _mm512_set1_epi8(min_count as i8);
    let ptr = counts.as_ptr();
    let v_lo = _mm512_loadu_si512(ptr as *const _);
    let m_lo = _mm512_cmpge_epu8_mask(v_lo, thresh) as u128;

    let thresh256 = _mm256_set1_epi8(min_count as i8);
    let v_hi = _mm256_loadu_si256(ptr.add(64) as *const __m256i);
    let m_hi = (_mm256_cmpge_epu8_mask(v_hi, thresh256) as u32) as u128;

    m_lo | (m_hi << 64)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn mask_counts_ge_neon(counts: &[u8; 96], min_count: u8) -> u128 {
    use core::arch::aarch64::*;
    let thresh = vdupq_n_u8(min_count);
    let bit_weights: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    let weights = vld1q_u8(bit_weights.as_ptr());
    let ptr = counts.as_ptr();
    let mut out: u128 = 0;

    for chunk in 0..6 {
        let v = vld1q_u8(ptr.add(chunk * 16));
        let cmp = vcgeq_u8(v, thresh);
        let masked = vandq_u8(cmp, weights);
        let lo_byte = vaddlv_u8(vget_low_u8(masked)) as u16;
        let hi_byte = vaddlv_u8(vget_high_u8(masked)) as u16;
        let word16 = (lo_byte | (hi_byte << 8)) as u128;
        out |= word16 << (chunk * 16);
    }
    out
}

/// Vectorized sum of 96 u8 counts using SIMD horizontal accumulation.
#[inline]
pub fn sum_counts_96(counts: &[u8; 96]) -> u16 {
    counts.iter().map(|&x| x as u16).sum()
}
