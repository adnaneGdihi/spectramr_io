//! x87 80-bit extended arithmetic, because nibabel builds the qform rotation in `np.longdouble`
//! (`get_qform_quaternion` returns float128), which on x86_64 Linux is the x87 80-bit format.
//! Each op loads both operands, computes in st(0) and stores the rounded 80-bit result, so the
//! sequence of roundings is numpy's. Off x86_64 the type falls back to f64 (within an ulp).

#[cfg(target_arch = "x86_64")]
mod imp {
    use std::arch::asm;

    /// An x87 extended value in its 10-byte memory format (padded to 16).
    #[derive(Clone, Copy)]
    #[repr(C, align(16))]
    pub struct F80([u8; 16]);

    macro_rules! binop {
        ($name:ident, $insn:literal) => {
            pub fn $name(self, b: F80) -> F80 {
                let mut o = F80([0; 16]);
                // SAFETY: loads two 80-bit values, one op on the x87 stack, stores, pops both;
                // the stack is empty on entry and exit as the x86_64 ABI requires.
                unsafe {
                    asm!(
                        "fld tbyte ptr [{b}]",
                        "fld tbyte ptr [{a}]",
                        concat!($insn, " st(0), st(1)"),
                        "fstp tbyte ptr [{o}]",
                        "fstp st(0)",
                        a = in(reg) self.0.as_ptr(),
                        b = in(reg) b.0.as_ptr(),
                        o = in(reg) o.0.as_mut_ptr(),
                        out("st(0)") _, out("st(1)") _, out("st(2)") _, out("st(3)") _,
                        out("st(4)") _, out("st(5)") _, out("st(6)") _, out("st(7)") _,
                    );
                }
                o
            }
        };
    }

    impl F80 {
        pub fn from_f64(x: f64) -> F80 {
            let mut o = F80([0; 16]);
            // SAFETY: f64 load (exact widening) and 80-bit store.
            unsafe {
                asm!(
                    "fld qword ptr [{x}]",
                    "fstp tbyte ptr [{o}]",
                    x = in(reg) &x,
                    o = in(reg) o.0.as_mut_ptr(),
                    out("st(0)") _, out("st(1)") _, out("st(2)") _, out("st(3)") _,
                    out("st(4)") _, out("st(5)") _, out("st(6)") _, out("st(7)") _,
                );
            }
            o
        }

        /// Round to nearest f64, as numpy's `longdouble -> float64` cast.
        pub fn to_f64(self) -> f64 {
            let mut x = 0f64;
            // SAFETY: 80-bit load and rounding f64 store.
            unsafe {
                asm!(
                    "fld tbyte ptr [{a}]",
                    "fstp qword ptr [{x}]",
                    a = in(reg) self.0.as_ptr(),
                    x = in(reg) &mut x,
                    out("st(0)") _, out("st(1)") _, out("st(2)") _, out("st(3)") _,
                    out("st(4)") _, out("st(5)") _, out("st(6)") _, out("st(7)") _,
                );
            }
            x
        }

        pub fn sqrt(self) -> F80 {
            let mut o = F80([0; 16]);
            // SAFETY: as `from_f64`, with one fsqrt.
            unsafe {
                asm!(
                    "fld tbyte ptr [{a}]",
                    "fsqrt",
                    "fstp tbyte ptr [{o}]",
                    a = in(reg) self.0.as_ptr(),
                    o = in(reg) o.0.as_mut_ptr(),
                    out("st(0)") _, out("st(1)") _, out("st(2)") _, out("st(3)") _,
                    out("st(4)") _, out("st(5)") _, out("st(6)") _, out("st(7)") _,
                );
            }
            o
        }

        binop!(add, "fadd");
        binop!(sub, "fsub");
        binop!(mul, "fmul");
        binop!(div, "fdiv");
    }
}

#[cfg(not(target_arch = "x86_64"))]
mod imp {
    #[derive(Clone, Copy)]
    pub struct F80(f64);

    impl F80 {
        pub fn from_f64(x: f64) -> F80 {
            F80(x)
        }
        pub fn to_f64(self) -> f64 {
            self.0
        }
        pub fn sqrt(self) -> F80 {
            F80(self.0.sqrt())
        }
        pub fn add(self, b: F80) -> F80 {
            F80(self.0 + b.0)
        }
        pub fn sub(self, b: F80) -> F80 {
            F80(self.0 - b.0)
        }
        pub fn mul(self, b: F80) -> F80 {
            F80(self.0 * b.0)
        }
        pub fn div(self, b: F80) -> F80 {
            F80(self.0 / b.0)
        }
    }
}

pub use imp::F80;
