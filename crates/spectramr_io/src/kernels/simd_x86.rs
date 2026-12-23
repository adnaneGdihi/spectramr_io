//! The AVX2 and AVX-512 registers of [`super::Vf`].

use super::{Job, Vf};
use std::arch::x86_64::*;

pub fn wide() -> bool {
    is_x86_feature_detected!("avx512f") && narrow()
}

pub fn narrow() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
}

#[target_feature(enable = "avx512f,avx2,fma")]
pub unsafe fn at_512(job: impl Job) {
    job.run::<__m512>();
}

#[target_feature(enable = "avx2,fma")]
pub unsafe fn at_256(job: impl Job) {
    job.run::<__m256>();
}

macro_rules! register {
    ($t:ty, $l:literal, $load:ident, $store:ident, $splat:ident;
     $($two:ident = $f2:ident),*; $($three:ident = $f3:ident),*; $($rest:item)*) => {
        // SAFETY, throughout: a register exists only below `at_512` or `at_256` (see `Vf`), whose
        // callers checked the CPU; the pointers are the caller's.
        impl Vf for $t {
            const L: usize = $l;
            #[inline(always)]
            unsafe fn load(p: *const f32) -> Self {
                unsafe { $load(p) }
            }
            #[inline(always)]
            unsafe fn store(self, p: *mut f32) {
                unsafe { $store(p, self) }
            }
            #[inline(always)]
            fn splat(v: f32) -> Self {
                unsafe { $splat(v) }
            }
            $(#[inline(always)]
            fn $two(self, b: Self) -> Self {
                unsafe { $f2(self, b) }
            })*
            $(#[inline(always)]
            fn $three(self, b: Self, c: Self) -> Self {
                unsafe { $f3(self, b, c) }
            })*
            $($rest)*
        }
    };
}

register! {
    __m256, 8, _mm256_loadu_ps, _mm256_storeu_ps, _mm256_set1_ps;
    add = _mm256_add_ps, sub = _mm256_sub_ps, mul = _mm256_mul_ps;
    madd = _mm256_fmadd_ps, msub = _mm256_fmsub_ps, nmadd = _mm256_fnmadd_ps;
    #[inline(always)]
    fn unzip(self, b: Self) -> (Self, Self) {
        // Within the halves, then the middle quarters change places.
        const ORDER: i32 = 0b11_01_10_00;
        unsafe {
            let even = _mm256_castps_pd(_mm256_shuffle_ps::<0b10_00_10_00>(self, b));
            let odd = _mm256_castps_pd(_mm256_shuffle_ps::<0b11_01_11_01>(self, b));
            (
                _mm256_castpd_ps(_mm256_permute4x64_pd::<ORDER>(even)),
                _mm256_castpd_ps(_mm256_permute4x64_pd::<ORDER>(odd)),
            )
        }
    }
    #[inline(always)]
    fn zip(self, b: Self) -> (Self, Self) {
        unsafe {
            let (lo, hi) = (_mm256_unpacklo_ps(self, b), _mm256_unpackhi_ps(self, b));
            (
                _mm256_permute2f128_ps::<0x20>(lo, hi),
                _mm256_permute2f128_ps::<0x31>(lo, hi),
            )
        }
    }
    // Half the shuffles of the default, which pays a second one per `zip` to cross the halves.
    #[inline(always)]
    unsafe fn transpose(r: *mut Self) {
        unsafe {
            for i in 0..4 {
                let (a, b) = (*r.add(i), *r.add(i + 4));
                *r.add(i) = _mm256_permute2f128_ps::<0x20>(a, b);
                *r.add(i + 4) = _mm256_permute2f128_ps::<0x31>(a, b);
            }
            for r in [r, r.add(4)] {
                for _ in 0..2 {
                    let [a, b, c, d] = *r.cast::<[Self; 4]>();
                    *r = _mm256_unpacklo_ps(a, c);
                    *r.add(1) = _mm256_unpackhi_ps(a, c);
                    *r.add(2) = _mm256_unpacklo_ps(b, d);
                    *r.add(3) = _mm256_unpackhi_ps(b, d);
                }
            }
        }
    }
}

register! {
    __m512, 16, _mm512_loadu_ps, _mm512_storeu_ps, _mm512_set1_ps;
    add = _mm512_add_ps, sub = _mm512_sub_ps, mul = _mm512_mul_ps;
    madd = _mm512_fmadd_ps, msub = _mm512_fmsub_ps, nmadd = _mm512_fnmadd_ps;
    #[inline(always)]
    fn unzip(self, b: Self) -> (Self, Self) {
        unsafe {
            let even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
            let odd = _mm512_or_si512(even, _mm512_set1_epi32(1));
            (
                _mm512_permutex2var_ps(self, even, b),
                _mm512_permutex2var_ps(self, odd, b),
            )
        }
    }
    #[inline(always)]
    fn zip(self, b: Self) -> (Self, Self) {
        unsafe {
            let lo = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
            let hi = _mm512_or_si512(lo, _mm512_set1_epi32(8));
            (
                _mm512_permutex2var_ps(self, lo, b),
                _mm512_permutex2var_ps(self, hi, b),
            )
        }
    }
}
