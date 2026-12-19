use anyhow::{bail, Result};
use std::ffi::c_void;
use std::ptr::NonNull;

#[cfg(not(feature = "cpu_stub"))]
mod raw {
    use std::ffi::c_void;

    #[repr(C)]
    pub struct CublasContext {
        _private: [u8; 0],
    }
    pub type CublasHandle = *mut CublasContext;

    extern "C" {
        pub fn sg_cuda_init(out_handle: *mut CublasHandle) -> i32;
        pub fn sg_cuda_destroy(handle: CublasHandle);
        pub fn sg_cuda_malloc(ptr: *mut *mut c_void, bytes: usize) -> i32;
        pub fn sg_cuda_free(ptr: *mut c_void) -> i32;
        pub fn sg_cuda_memcpy_h2d(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
        pub fn sg_cuda_memcpy_d2h(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
        pub fn sg_cuda_sync() -> i32;
        pub fn sg_cuda_mem_info(free_bytes: *mut usize, total_bytes: *mut usize) -> i32;

        pub fn sg_dequant_fp8_to_bf16(
            w_fp8: *const c_void,
            weight_scale: f32,
            out_bf16: *mut c_void,
            numel: i64,
        ) -> i32;

        pub fn sg_dequant_nvfp4_to_bf16(
            w_u8: *const c_void,
            w_scale: *const c_void,
            weight_scale_2: f32,
            out_bf16: *mut c_void,
            out_dim: i32,
            in_dim: i32,
        ) -> i32;

        pub fn sg_rmsnorm_bf16(
            x: *const c_void,
            w: *const c_void,
            out: *mut c_void,
            seq_len: i32,
            hidden_size: i32,
            eps: f32,
        ) -> i32;

        pub fn sg_yarn_rope_l4(
            q: *mut c_void,
            k: *mut c_void,
            inv_freq: *const f32,
            seq_len: i32,
            num_q_heads: i32,
            num_kv_heads: i32,
            head_dim: i32,
            mscale: f32,
            l4_beta: f32,
            orig_max_pos: f32,
        ) -> i32;

        pub fn sg_bidirectional_flash_attn(
            q: *const c_void,
            k: *const c_void,
            v: *const c_void,
            out: *mut c_void,
            seq_len: i32,
            num_q_heads: i32,
            num_kv_heads: i32,
            sm_scale: f32,
        ) -> i32;

        pub fn sg_swiglu_bf16(
            gate: *const c_void,
            up: *const c_void,
            out: *mut c_void,
            numel: i64,
        ) -> i32;

        pub fn sg_residual_add_bf16(dst: *mut c_void, src: *const c_void, numel: i64) -> i32;

        pub fn sg_gemm_bf16(
            handle: CublasHandle,
            a_row_mk: *const c_void,
            b_row_nk: *const c_void,
            c_row_mn: *mut c_void,
            m: i32,
            n: i32,
            k: i32,
        ) -> i32;
    }
}

#[cfg(not(feature = "cpu_stub"))]
fn check_cuda(code: i32, op: &str) -> Result<()> {
    if code == 0 {
        Ok(())
    } else if code >= 10000 {
        bail!("cuBLAS error {} during {}", code - 10000, op)
    } else {
        bail!("CUDA error {} during {}", code, op)
    }
}

#[cfg(not(feature = "cpu_stub"))]
fn check_buf_bytes(buf: &DeviceBuf, required: usize, label: &str) -> Result<()> {
    if buf.bytes() < required {
        bail!(
            "DeviceBuf '{}' too small: {} bytes < required {} bytes",
            label,
            buf.bytes(),
            required
        );
    }
    Ok(())
}

#[cfg(not(feature = "cpu_stub"))]
fn checked_mul2(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| anyhow::anyhow!("Integer overflow computing {} * {}", a, b))
}

#[cfg(not(feature = "cpu_stub"))]
fn checked_mul3(a: usize, b: usize, c: usize) -> Result<usize> {
    a.checked_mul(b)
        .and_then(|ab| ab.checked_mul(c))
        .ok_or_else(|| anyhow::anyhow!("Integer overflow computing {} * {} * {}", a, b, c))
}

#[cfg(not(feature = "cpu_stub"))]
fn to_i32(v: usize, name: &str) -> Result<i32> {
    i32::try_from(v).map_err(|_| anyhow::anyhow!("Dimension '{}' = {} exceeds i32::MAX", name, v))
}

#[cfg(not(feature = "cpu_stub"))]
fn to_i64(v: usize, name: &str) -> Result<i64> {
    i64::try_from(v).map_err(|_| anyhow::anyhow!("Dimension '{}' = {} exceeds i64::MAX", name, v))
}

/// RAII GPU device memory allocation.
pub struct DeviceBuf {
    #[cfg_attr(feature = "cpu_stub", allow(dead_code))]
    ptr: NonNull<c_void>,
    bytes: usize,
}

// DeviceBuf owns an exclusive CUDA allocation and is only accessed behind Mutex<DecisionEngine>.
unsafe impl Send for DeviceBuf {}

impl DeviceBuf {
    #[cfg(not(feature = "cpu_stub"))]
    pub fn alloc(bytes: usize) -> Result<Self> {
        let alloc_bytes = bytes.max(16);
        let mut raw_ptr: *mut c_void = std::ptr::null_mut();
        let rc = unsafe { raw::sg_cuda_malloc(&mut raw_ptr, alloc_bytes) };
        check_cuda(rc, "cudaMalloc")?;
        let ptr = NonNull::new(raw_ptr)
            .ok_or_else(|| anyhow::anyhow!("cudaMalloc returned null for {} bytes", alloc_bytes))?;
        Ok(Self {
            ptr,
            bytes: alloc_bytes,
        })
    }

    #[cfg(feature = "cpu_stub")]
    pub fn alloc(_bytes: usize) -> Result<Self> {
        bail!("CUDA is not available in cpu_stub builds (build on Linux with nvcc)")
    }

    #[cfg(not(feature = "cpu_stub"))]
    pub fn from_host_bytes(data: &[u8]) -> Result<Self> {
        let buf = Self::alloc(data.len())?;
        buf.copy_from_host(data)?;
        Ok(buf)
    }

    #[cfg(feature = "cpu_stub")]
    pub fn from_host_bytes(_data: &[u8]) -> Result<Self> {
        bail!("CUDA is not available in cpu_stub builds")
    }

    #[cfg(not(feature = "cpu_stub"))]
    pub fn copy_from_host(&self, data: &[u8]) -> Result<()> {
        if data.len() > self.bytes {
            bail!(
                "H2D copy overflow: {} bytes > device buffer {} bytes",
                data.len(),
                self.bytes
            );
        }
        if data.is_empty() {
            return Ok(());
        }
        let rc = unsafe {
            raw::sg_cuda_memcpy_h2d(self.ptr.as_ptr(), data.as_ptr() as *const c_void, data.len())
        };
        check_cuda(rc, "cudaMemcpy H2D")
    }

    #[cfg(feature = "cpu_stub")]
    pub fn copy_from_host(&self, _data: &[u8]) -> Result<()> {
        bail!("CUDA is not available in cpu_stub builds")
    }

    #[cfg(not(feature = "cpu_stub"))]
    pub fn copy_slice_to_host(&self, byte_offset: usize, dst: &mut [u8]) -> Result<()> {
        let end = byte_offset
            .checked_add(dst.len())
            .ok_or_else(|| anyhow::anyhow!("D2H offset overflow"))?;
        if end > self.bytes {
            bail!(
                "D2H copy out of bounds: {}..{} > {} bytes",
                byte_offset,
                end,
                self.bytes
            );
        }
        if dst.is_empty() {
            return Ok(());
        }
        let src = unsafe { (self.ptr.as_ptr() as *const u8).add(byte_offset) as *const c_void };
        let rc = unsafe { raw::sg_cuda_memcpy_d2h(dst.as_mut_ptr() as *mut c_void, src, dst.len()) };
        check_cuda(rc, "cudaMemcpy D2H")
    }

    #[cfg(feature = "cpu_stub")]
    pub fn copy_slice_to_host(&self, _byte_offset: usize, _dst: &mut [u8]) -> Result<()> {
        bail!("CUDA is not available in cpu_stub builds")
    }

    #[cfg_attr(feature = "cpu_stub", allow(dead_code))]
    pub fn as_ptr(&self) -> *const c_void {
        self.ptr.as_ptr() as *const c_void
    }

    #[cfg_attr(feature = "cpu_stub", allow(dead_code))]
    pub fn as_mut_ptr(&self) -> *mut c_void {
        self.ptr.as_ptr()
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

impl Drop for DeviceBuf {
    fn drop(&mut self) {
        #[cfg(not(feature = "cpu_stub"))]
        unsafe {
            let _ = raw::sg_cuda_free(self.ptr.as_ptr());
        }
    }
}

/// CUDA device + cuBLAS handle wrapper with bounds-checked safe wrappers.
pub struct CudaContext {
    #[cfg(not(feature = "cpu_stub"))]
    cublas: raw::CublasHandle,
}

unsafe impl Send for CudaContext {}

impl CudaContext {
    #[cfg(not(feature = "cpu_stub"))]
    pub fn new() -> Result<Self> {
        let mut handle: raw::CublasHandle = std::ptr::null_mut();
        let rc = unsafe { raw::sg_cuda_init(&mut handle) };
        check_cuda(rc, "sg_cuda_init")?;
        Ok(Self { cublas: handle })
    }

    #[cfg(feature = "cpu_stub")]
    pub fn new() -> Result<Self> {
        bail!("CUDA is not available in cpu_stub builds (compile on Linux with nvcc)")
    }

    #[cfg(not(feature = "cpu_stub"))]
    pub fn mem_info() -> Result<(usize, usize)> {
        let mut free: usize = 0;
        let mut total: usize = 0;
        let rc = unsafe { raw::sg_cuda_mem_info(&mut free, &mut total) };
        check_cuda(rc, "cudaMemGetInfo")?;
        Ok((free, total))
    }

    #[cfg(feature = "cpu_stub")]
    pub fn mem_info() -> Result<(usize, usize)> {
        Ok((0, 0))
    }

    #[cfg(not(feature = "cpu_stub"))]
    pub fn sync(&self) -> Result<()> {
        let rc = unsafe { raw::sg_cuda_sync() };
        check_cuda(rc, "cudaDeviceSynchronize")
    }

    #[cfg(feature = "cpu_stub")]
    pub fn sync(&self) -> Result<()> {
        bail!("cpu_stub")
    }

    #[cfg(not(feature = "cpu_stub"))]
    pub fn dequant_fp8_to_bf16(
        &self,
        w_fp8: &DeviceBuf,
        weight_scale: f32,
        out_bf16: &DeviceBuf,
        numel: usize,
    ) -> Result<()> {
        check_buf_bytes(w_fp8, numel, "w_fp8")?;
        check_buf_bytes(out_bf16, checked_mul2(numel, 2)?, "out_bf16")?;
        let rc = unsafe {
            raw::sg_dequant_fp8_to_bf16(
                w_fp8.as_ptr(),
                weight_scale,
                out_bf16.as_mut_ptr(),
                to_i64(numel, "numel")?,
            )
        };
        check_cuda(rc, "sg_dequant_fp8_to_bf16")
    }

    #[cfg(feature = "cpu_stub")]
    pub fn dequant_fp8_to_bf16(&self, _: &DeviceBuf, _: f32, _: &DeviceBuf, _: usize) -> Result<()> {
        bail!("cpu_stub")
    }

    #[cfg(not(feature = "cpu_stub"))]
    pub fn dequant_nvfp4_to_bf16(
        &self,
        w_u8: &DeviceBuf,
        w_scale: &DeviceBuf,
        weight_scale_2: f32,
        out_bf16: &DeviceBuf,
        out_dim: usize,
        in_dim: usize,
    ) -> Result<()> {
        if in_dim < 16 || in_dim % 16 != 0 {
            bail!("NVFP4 in_dim {} must be >= 16 and divisible by 16", in_dim);
        }
        check_buf_bytes(w_u8, checked_mul2(out_dim, in_dim / 2)?, "w_u8")?;
        check_buf_bytes(w_scale, checked_mul2(out_dim, in_dim / 16)?, "w_scale")?;
        check_buf_bytes(out_bf16, checked_mul3(out_dim, in_dim, 2)?, "out_bf16")?;
        let rc = unsafe {
            raw::sg_dequant_nvfp4_to_bf16(
                w_u8.as_ptr(),
                w_scale.as_ptr(),
                weight_scale_2,
                out_bf16.as_mut_ptr(),
                to_i32(out_dim, "out_dim")?,
                to_i32(in_dim, "in_dim")?,
            )
        };
        check_cuda(rc, "sg_dequant_nvfp4_to_bf16")
    }

    #[cfg(feature = "cpu_stub")]
    pub fn dequant_nvfp4_to_bf16(
        &self,
        _: &DeviceBuf,
        _: &DeviceBuf,
        _: f32,
        _: &DeviceBuf,
        _: usize,
        _: usize,
    ) -> Result<()> {
        bail!("cpu_stub")
    }

    #[cfg(not(feature = "cpu_stub"))]
    pub fn rmsnorm_bf16(
        &self,
        x: &DeviceBuf,
        w: &DeviceBuf,
        out: &DeviceBuf,
        seq_len: usize,
        hidden_size: usize,
        eps: f32,
    ) -> Result<()> {
        let act_bytes = checked_mul3(seq_len, hidden_size, 2)?;
        let w_bytes = checked_mul2(hidden_size, 2)?;
        check_buf_bytes(x, act_bytes, "rmsnorm.x")?;
        check_buf_bytes(w, w_bytes, "rmsnorm.w")?;
        check_buf_bytes(out, act_bytes, "rmsnorm.out")?;
        let rc = unsafe {
            raw::sg_rmsnorm_bf16(
                x.as_ptr(),
                w.as_ptr(),
                out.as_mut_ptr(),
                to_i32(seq_len, "seq_len")?,
                to_i32(hidden_size, "hidden_size")?,
                eps,
            )
        };
        check_cuda(rc, "sg_rmsnorm_bf16")
    }

    #[cfg(feature = "cpu_stub")]
    pub fn rmsnorm_bf16(
        &self,
        _: &DeviceBuf,
        _: &DeviceBuf,
        _: &DeviceBuf,
        _: usize,
        _: usize,
        _: f32,
    ) -> Result<()> {
        bail!("cpu_stub")
    }

    #[cfg(not(feature = "cpu_stub"))]
    #[allow(clippy::too_many_arguments)]
    pub fn yarn_rope_l4(
        &self,
        q: &DeviceBuf,
        k: &DeviceBuf,
        inv_freq: &DeviceBuf,
        seq_len: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        mscale: f32,
        l4_beta: f32,
        orig_max_pos: f32,
    ) -> Result<()> {
        let q_bytes = checked_mul3(seq_len, checked_mul2(num_q_heads, head_dim)?, 2)?;
        let k_bytes = checked_mul3(seq_len, checked_mul2(num_kv_heads, head_dim)?, 2)?;
        let freq_bytes = checked_mul2(head_dim / 2, 4)?;
        check_buf_bytes(q, q_bytes, "rope.q")?;
        check_buf_bytes(k, k_bytes, "rope.k")?;
        check_buf_bytes(inv_freq, freq_bytes, "rope.inv_freq")?;
        let rc = unsafe {
            raw::sg_yarn_rope_l4(
                q.as_mut_ptr(),
                k.as_mut_ptr(),
                inv_freq.as_ptr() as *const f32,
                to_i32(seq_len, "seq_len")?,
                to_i32(num_q_heads, "num_q_heads")?,
                to_i32(num_kv_heads, "num_kv_heads")?,
                to_i32(head_dim, "head_dim")?,
                mscale,
                l4_beta,
                orig_max_pos,
            )
        };
        check_cuda(rc, "sg_yarn_rope_l4")
    }

    #[cfg(feature = "cpu_stub")]
    #[allow(clippy::too_many_arguments)]
    pub fn yarn_rope_l4(
        &self,
        _: &DeviceBuf,
        _: &DeviceBuf,
        _: &DeviceBuf,
        _: usize,
        _: usize,
        _: usize,
        _: usize,
        _: f32,
        _: f32,
        _: f32,
    ) -> Result<()> {
        bail!("cpu_stub")
    }

    #[cfg(not(feature = "cpu_stub"))]
    #[allow(clippy::too_many_arguments)]
    pub fn bidirectional_flash_attn(
        &self,
        q: &DeviceBuf,
        k: &DeviceBuf,
        v: &DeviceBuf,
        out: &DeviceBuf,
        seq_len: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        sm_scale: f32,
    ) -> Result<()> {
        let q_bytes = checked_mul3(seq_len, checked_mul2(num_q_heads, 128)?, 2)?;
        let kv_bytes = checked_mul3(seq_len, checked_mul2(num_kv_heads, 128)?, 2)?;
        check_buf_bytes(q, q_bytes, "attn.q")?;
        check_buf_bytes(k, kv_bytes, "attn.k")?;
        check_buf_bytes(v, kv_bytes, "attn.v")?;
        check_buf_bytes(out, q_bytes, "attn.out")?;
        let rc = unsafe {
            raw::sg_bidirectional_flash_attn(
                q.as_ptr(),
                k.as_ptr(),
                v.as_ptr(),
                out.as_mut_ptr(),
                to_i32(seq_len, "seq_len")?,
                to_i32(num_q_heads, "num_q_heads")?,
                to_i32(num_kv_heads, "num_kv_heads")?,
                sm_scale,
            )
        };
        check_cuda(rc, "sg_bidirectional_flash_attn")
    }

    #[cfg(feature = "cpu_stub")]
    #[allow(clippy::too_many_arguments)]
    pub fn bidirectional_flash_attn(
        &self,
        _: &DeviceBuf,
        _: &DeviceBuf,
        _: &DeviceBuf,
        _: &DeviceBuf,
        _: usize,
        _: usize,
        _: usize,
        _: f32,
    ) -> Result<()> {
        bail!("cpu_stub")
    }

    #[cfg(not(feature = "cpu_stub"))]
    pub fn swiglu_bf16(
        &self,
        gate: &DeviceBuf,
        up: &DeviceBuf,
        out: &DeviceBuf,
        numel: usize,
    ) -> Result<()> {
        let bytes = checked_mul2(numel, 2)?;
        check_buf_bytes(gate, bytes, "swiglu.gate")?;
        check_buf_bytes(up, bytes, "swiglu.up")?;
        check_buf_bytes(out, bytes, "swiglu.out")?;
        let rc = unsafe {
            raw::sg_swiglu_bf16(
                gate.as_ptr(),
                up.as_ptr(),
                out.as_mut_ptr(),
                to_i64(numel, "numel")?,
            )
        };
        check_cuda(rc, "sg_swiglu_bf16")
    }

    #[cfg(feature = "cpu_stub")]
    pub fn swiglu_bf16(&self, _: &DeviceBuf, _: &DeviceBuf, _: &DeviceBuf, _: usize) -> Result<()> {
        bail!("cpu_stub")
    }

    #[cfg(not(feature = "cpu_stub"))]
    pub fn residual_add_bf16(&self, dst: &DeviceBuf, src: &DeviceBuf, numel: usize) -> Result<()> {
        let bytes = checked_mul2(numel, 2)?;
        check_buf_bytes(dst, bytes, "res_add.dst")?;
        check_buf_bytes(src, bytes, "res_add.src")?;
        let rc = unsafe {
            raw::sg_residual_add_bf16(dst.as_mut_ptr(), src.as_ptr(), to_i64(numel, "numel")?)
        };
        check_cuda(rc, "sg_residual_add_bf16")
    }

    #[cfg(feature = "cpu_stub")]
    pub fn residual_add_bf16(&self, _: &DeviceBuf, _: &DeviceBuf, _: usize) -> Result<()> {
        bail!("cpu_stub")
    }

    /// Row-major `C[m, n] = A[m, k] * B[n, k]^T`
    #[cfg(not(feature = "cpu_stub"))]
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_bf16(
        &self,
        a: &DeviceBuf,
        b: &DeviceBuf,
        c: &DeviceBuf,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        check_buf_bytes(a, checked_mul3(m, k, 2)?, "gemm.a")?;
        check_buf_bytes(b, checked_mul3(n, k, 2)?, "gemm.b")?;
        check_buf_bytes(c, checked_mul3(m, n, 2)?, "gemm.c")?;
        let rc = unsafe {
            raw::sg_gemm_bf16(
                self.cublas,
                a.as_ptr(),
                b.as_ptr(),
                c.as_mut_ptr(),
                to_i32(m, "m")?,
                to_i32(n, "n")?,
                to_i32(k, "k")?,
            )
        };
        check_cuda(rc, "sg_gemm_bf16")
    }

    #[cfg(feature = "cpu_stub")]
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_bf16(
        &self,
        _: &DeviceBuf,
        _: &DeviceBuf,
        _: &DeviceBuf,
        _: usize,
        _: usize,
        _: usize,
    ) -> Result<()> {
        bail!("cpu_stub")
    }
}

impl Drop for CudaContext {
    fn drop(&mut self) {
        #[cfg(not(feature = "cpu_stub"))]
        unsafe {
            raw::sg_cuda_destroy(self.cublas);
        }
    }
}
