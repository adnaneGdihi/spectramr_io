//! hipRTC: a CUDA kernel module compiled for an AMD GPU, or by chipStar to SPIR-V.

use super::{fail, library, sym};
use crate::backend::cuda::runtime::rt::Module;
use crate::core::error::Result;
use libloading::Library;
use std::ffi::{CString, c_char, c_int, c_void};
use std::path::Path;

const PRELUDE: &str = include_str!("prelude.cuh");
/// The device table of argument widths a module ends with.
pub(super) const WIDTHS: &str = "spectramr_widths";

/// NVRTC's float mode (`cuda::runtime::rt::FLAGS`) in clang's words: no contraction, rounded
/// float32 division and square root, subnormals kept.
const AMD: [&str; 3] = [
    "-ffp-contract=off",
    "-fhip-fp32-correctly-rounded-divide-sqrt",
    "-fno-gpu-flush-denormals-to-zero",
];

/// What a module is compiled for.
pub enum Target<'a> {
    /// An AMD ISA (`gfx90a`).
    Gfx(&'a str),
    /// The ISA of the current HIP device.
    Device,
    /// chipStar's SPIR-V, which takes no AMD flag.
    Spirv,
}

type Program = *mut c_void;
type Strings = *const *const c_char;
type Create = unsafe extern "C" fn(
    *mut Program,
    *const c_char,
    *const c_char,
    c_int,
    Strings,
    Strings,
) -> i32;
type Compile = unsafe extern "C" fn(Program, c_int, Strings) -> i32;
type Size = unsafe extern "C" fn(Program, *mut usize) -> i32;
type Bytes = unsafe extern "C" fn(Program, *mut c_char) -> i32;
type Destroy = unsafe extern "C" fn(*mut Program) -> i32;

pub struct Rtc {
    create: Create,
    compile: Compile,
    log_size: Size,
    log: Bytes,
    code_size: Size,
    code: Bytes,
    destroy: Destroy,
    _lib: Library,
}

/// `m`'s source as HIP: the prelude, the kernels, and one row of argument widths per kernel.
pub(super) fn source(m: &Module) -> String {
    let row = |k: &&str| format!("warp32_params<decltype({k})>::row,");
    let rows: String = m.kernels.iter().map(row).collect();
    let (name, n) = (m.name, m.kernels.len());
    format!(
        "{PRELUDE}\n#line 1 \"{name}\"\n{}\nextern \"C\" __device__ __attribute__((used)) \
         const warp32_row {WIDTHS}[{n}] = {{{rows}}};\n",
        m.source
    )
}

impl Rtc {
    pub fn open(path: &Path) -> Result<Rtc> {
        let lib = library(path)?;
        Ok(Rtc {
            create: sym(&lib, "hiprtcCreateProgram")?,
            compile: sym(&lib, "hiprtcCompileProgram")?,
            log_size: sym(&lib, "hiprtcGetProgramLogSize")?,
            log: sym(&lib, "hiprtcGetProgramLog")?,
            code_size: sym(&lib, "hiprtcGetCodeSize")?,
            code: sym(&lib, "hiprtcGetCode")?,
            destroy: sym(&lib, "hiprtcDestroyProgram")?,
            _lib: lib,
        })
    }

    /// The code object of `m`, or the compiler's log.
    pub fn compile(&self, m: &Module, target: &Target) -> Result<Vec<u8>> {
        self.build(m.name, &source(m), target)
    }

    pub(super) fn build(&self, name: &str, src: &str, target: &Target) -> Result<Vec<u8>> {
        let mut opts: Vec<String> = AMD.map(String::from).into();
        match target {
            Target::Gfx(isa) => opts.push(format!("--offload-arch={isa}")),
            Target::Device => {}
            Target::Spirv => opts.truncate(1),
        }
        let c = |s: &str| CString::new(s).map_err(|e| fail(format!("{name}: {e}")));
        let (src, file) = (c(src)?, c(name)?);
        let opts = opts.iter().map(|o| c(o)).collect::<Result<Vec<_>>>()?;
        let ptrs: Vec<_> = opts.iter().map(|o| o.as_ptr()).collect();
        let (null, mut p) = (std::ptr::null(), std::ptr::null_mut());
        // SAFETY: every pointer outlives its call; `p` is live until `destroy`.
        unsafe {
            let r = (self.create)(&mut p, src.as_ptr(), file.as_ptr(), 0, null, null);
            if r != 0 {
                return Err(fail(format!("hiprtcCreateProgram {name}: status {r}")));
            }
            let r = (self.compile)(p, ptrs.len() as c_int, ptrs.as_ptr());
            let (size, get) = if r == 0 {
                (self.code_size, self.code)
            } else {
                (self.log_size, self.log)
            };
            let mut n = 0;
            let mut out = Vec::new();
            let mut read = size(p, &mut n);
            if read == 0 {
                out = vec![0u8; n];
                read = get(p, out.as_mut_ptr().cast());
            }
            (self.destroy)(&mut p);
            if r != 0 {
                let log = String::from_utf8_lossy(&out);
                return Err(fail(format!("compile {name}: status {r} ({log})")));
            }
            if read != 0 || out.is_empty() {
                return Err(fail(format!("hiprtcGetCode {name}: status {read}")));
            }
            Ok(out)
        }
    }
}
