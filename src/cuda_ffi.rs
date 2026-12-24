use anyhow::{bail, Result};
use std::ffi::c_void;
use std::ptr::NonNull;

/// Values match the attention selector in sg_cuda_init. Auto resolves on the device.
#[derive(Clone, Copy, Debug, Eq, PartialEq, clap::ValueEnum, serde::Serialize)]
#[serde(rename_all = "lowercase")]
#[repr(i32)]
pub enum Attention {
    Auto = 0,
    Wmma = 1,
    Mma = 2,
}

/// Source and scale preparation for the activation quantizers.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(i32)]
pub enum QuantSource {
    Values = 0,
    MaxReady = 1,
    GateUp = 2,
}

#[cfg(not(feature = "cpu_stub"))]
mod raw {
    use std::ffi::c_void;

    extern "C" {
        pub fn sg_cuda_init(out_ctx: *mut *mut c_void, attention: *mut i32) -> i32;
        pub fn sg_cuda_destroy(ctx: *mut c_void);
        pub fn sg_cuda_malloc(ptr: *mut *mut c_void, bytes: usize) -> i32;
        pub fn sg_cuda_free(ptr: *mut c_void) -> i32;
        pub fn sg_cuda_memcpy_h2d(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
        pub fn sg_cuda_memcpy_h2d_async(
            ctx: *mut c_void,
            dst: *mut c_void,
            src: *const c_void,
            bytes: usize,
        ) -> i32;
        pub fn sg_cuda_memcpy_d2h(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
        pub fn sg_cuda_sync(ctx: *mut c_void) -> i32;
        pub fn sg_cuda_sync_device() -> i32;
        pub fn sg_cuda_mem_info(free_bytes: *mut usize, total_bytes: *mut usize) -> i32;

        pub fn sg_graph_has(ctx: *mut c_void, bucket: i32) -> i32;
        pub fn sg_graph_begin_capture(ctx: *mut c_void) -> i32;
        pub fn sg_graph_end_capture(ctx: *mut c_void, bucket: i32) -> i32;
        pub fn sg_graph_abort_capture(ctx: *mut c_void);
        pub fn sg_graph_launch(ctx: *mut c_void, bucket: i32) -> i32;

        pub fn sg_quant_bf16_to_fp8(
            ctx: *mut c_void,
            x_bf16: *const c_void,
            d_absmax_bits: *mut c_void,
            out_fp8: *mut c_void,
            out_act_scale: *mut c_void,
            d_seq_len: *const c_void,
            seq_len: i32,
            m_pad: i32,
            in_dim: i32,
            source: i32,
            input_scale: f32,
        ) -> i32;

        pub fn sg_quant_bf16_to_nvfp4(
            ctx: *mut c_void,
            x_bf16: *const c_void,
            d_absmax_bits: *mut c_void,
            out_fp4: *mut c_void,
            out_scales_sw: *mut c_void,
            out_act_scale_2: *mut c_void,
            d_seq_len: *const c_void,
            seq_len: i32,
            m_pad: i32,
            in_dim: i32,
            source: i32,
            input_scale: f32,
        ) -> i32;

        pub fn sg_gemm_fp8_lt(
            ctx: *mut c_void,
            a_fp8: *const c_void,
            d_act_scale: *const c_void,
            b_fp8: *const c_void,
            d_weight_scale: *const c_void,
            c_bf16: *mut c_void,
            m_pad: i32,
            n: i32,
            k: i32,
            workspace: *mut c_void,
            ws_bytes: usize,
        ) -> i32;

        pub fn sg_gemm_nvfp4_lt(
            ctx: *mut c_void,
            a_fp4: *const c_void,
            a_scales_sw: *const c_void,
            d_act_scale_2: *const c_void,
            b_fp4: *const c_void,
            b_scales_sw: *const c_void,
            weight_scale_2: f32,
            d_alpha_beta: *mut c_void,
            c_bf16: *mut c_void,
            m_pad: i32,
            n: i32,
            k: i32,
            workspace: *mut c_void,
            ws_bytes: usize,
        ) -> i32;

        pub fn sg_rmsnorm_quant_4096(
            ctx: *mut c_void,
            x: *mut c_void,
            delta: *const c_void,
            w: *const c_void,
            out: *mut c_void,
            scales: *mut c_void,
            out_scale: *mut c_void,
            d_seq_len: *const c_void,
            grid_rows: i32,
            m_pad: i32,
            eps: f32,
            input_scale: f32,
        ) -> i32;

        pub fn sg_rmsnorm_fused_bf16(
            ctx: *mut c_void,
            x: *mut c_void,
            delta: *const c_void,
            w: *const c_void,
            out: *mut c_void,
            out_absmax_bits: *mut c_void,
            d_seq_len: *const c_void,
            grid_rows: i32,
            hidden_size: i32,
            eps: f32,
        ) -> i32;

        pub fn sg_split_qkv_yarn_rope_l4(
            ctx: *mut c_void,
            qkv: *const c_void,
            q_out: *mut c_void,
            k_out: *mut c_void,
            v_out: *mut c_void,
            inv_freq: *const f32,
            d_pos_ids: *const c_void,
            d_seq_len: *const c_void,
            grid_rows: i32,
            num_q_heads: i32,
            num_kv_heads: i32,
            head_dim: i32,
            mscale: f32,
            l4_beta: f32,
            orig_max_pos: f32,
        ) -> i32;

        pub fn sg_yarn_rope_l4(
            ctx: *mut c_void,
            q: *mut c_void,
            k: *mut c_void,
            inv_freq: *const f32,
            d_pos_ids: *const c_void,
            d_seq_len: *const c_void,
            grid_rows: i32,
            num_q_heads: i32,
            num_kv_heads: i32,
            head_dim: i32,
            mscale: f32,
            l4_beta: f32,
            orig_max_pos: f32,
        ) -> i32;

        pub fn sg_bidirectional_flash_attn(
            ctx: *mut c_void,
            q: *const c_void,
            k: *const c_void,
            v: *const c_void,
            out: *mut c_void,
            d_seq_offsets: *const c_void,
            d_tile_seq_idx: *const c_void,
            d_tile_q_offset: *const c_void,
            num_q_tiles: i32,
            fixed_seq_len: i32,
            num_q_heads: i32,
            num_kv_heads: i32,
            sm_scale: f32,
            residual: *const c_void,
            gathered: *mut c_void,
            readouts: i32,
        ) -> i32;

        pub fn sg_swiglu_bf16(
            ctx: *mut c_void,
            gate: *const c_void,
            up: *const c_void,
            out: *mut c_void,
            d_seq_len: *const c_void,
            grid_rows: i32,
            dim: i32,
        ) -> i32;

        pub fn sg_swiglu_interleaved_absmax_bf16(
            ctx: *mut c_void,
            gate_up: *const c_void,
            out: *mut c_void,
            out_absmax_bits: *mut c_void,
            d_seq_len: *const c_void,
            grid_rows: i32,
            dim: i32,
        ) -> i32;

        pub fn sg_residual_add_bf16(
            ctx: *mut c_void,
            dst: *mut c_void,
            src: *const c_void,
            d_seq_len: *const c_void,
            grid_rows: i32,
            dim: i32,
        ) -> i32;
    }
}

#[cfg(not(feature = "cpu_stub"))]
fn check_cuda(code: i32, op: &str) -> Result<()> {
    if code == 0 {
        Ok(())
    } else if code == 10099 {
        bail!(
            "cuBLASLt found no supported heuristic algorithm during {}",
            op
        )
    } else if code >= 10000 {
        bail!("cuBLASLt error {} during {}", code - 10000, op)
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

/// RAII GPU device memory allocation.
pub struct DeviceBuf {
    #[cfg_attr(feature = "cpu_stub", allow(dead_code))]
    ptr: NonNull<c_void>,
    bytes: usize,
}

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
            raw::sg_cuda_memcpy_h2d(
                self.ptr.as_ptr(),
                data.as_ptr() as *const c_void,
                data.len(),
            )
        };
        check_cuda(rc, "cudaMemcpy H2D")
    }

    #[cfg(feature = "cpu_stub")]
    #[allow(dead_code)]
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
        let rc =
            unsafe { raw::sg_cuda_memcpy_d2h(dst.as_mut_ptr() as *mut c_void, src, dst.len()) };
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

/// CUDA device + dedicated stream + cuBLASLt heuristic cache + CUDA Graph cache.
pub struct CudaContext {
    pub attention: Attention,
    #[cfg(not(feature = "cpu_stub"))]
    ctx: *mut c_void,
}

unsafe impl Send for CudaContext {}

impl CudaContext {
    #[cfg(not(feature = "cpu_stub"))]
    pub fn new(attention: Attention) -> Result<Self> {
        let mut ctx: *mut c_void = std::ptr::null_mut();
        let mut mode = attention as i32;
        let rc = unsafe { raw::sg_cuda_init(&mut ctx, &mut mode) };
        check_cuda(rc, "sg_cuda_init")?;
        let attention = match mode {
            1 => Attention::Wmma,
            2 => Attention::Mma,
            _ => {
                unsafe { raw::sg_cuda_destroy(ctx) };
                bail!("unrecognized attention mode from CUDA: {mode}");
            }
        };
        Ok(Self { ctx, attention })
    }

    #[cfg(feature = "cpu_stub")]
    pub fn new(_attention: Attention) -> Result<Self> {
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
        let rc = unsafe { raw::sg_cuda_sync(self.ctx) };
        check_cuda(rc, "cudaStreamSynchronize")
    }

    #[cfg(feature = "cpu_stub")]
    pub fn sync(&self) -> Result<()> {
        bail!("cpu_stub")
    }

    #[cfg(not(feature = "cpu_stub"))]
    pub fn sync_device(&self) -> Result<()> {
        let rc = unsafe { raw::sg_cuda_sync_device() };
        check_cuda(rc, "cudaDeviceSynchronize")
    }

    #[cfg(feature = "cpu_stub")]
    pub fn sync_device(&self) -> Result<()> {
        bail!("cpu_stub")
    }

    /// Keep host inputs borrowed through the last use on this stream. Pageable
    /// transfers may return before the copy has finished, even for a scalar.
    /// The ordinary path has one synchronization, after all the kernels.
    pub fn with_uploads<T>(
        &self,
        uploads: &[(&DeviceBuf, &[u8])],
        run: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        struct Pending<'a>(Option<&'a CudaContext>);
        impl Drop for Pending<'_> {
            fn drop(&mut self) {
                // Also drain the stream on a partial submission or unwind.
                if let Some(ctx) = self.0 {
                    let _ = ctx.sync();
                }
            }
        }
        let mut pending = Pending(Some(self));
        for &(dst, data) in uploads {
            self.memcpy_h2d_async(dst, data)?;
        }
        let output = run()?;
        let result = self.sync();
        pending.0 = None;
        result?;
        Ok(output)
    }

    // Called only inside with_uploads so that the source stays alive.
    #[cfg(not(feature = "cpu_stub"))]
    fn memcpy_h2d_async(&self, dst: &DeviceBuf, data: &[u8]) -> Result<()> {
        if data.len() > dst.bytes() {
            bail!(
                "Async H2D copy overflow: {} bytes > device buffer {} bytes",
                data.len(),
                dst.bytes()
            );
        }
        if data.is_empty() {
            return Ok(());
        }
        let rc = unsafe {
            raw::sg_cuda_memcpy_h2d_async(
                self.ctx,
                dst.as_mut_ptr(),
                data.as_ptr() as *const c_void,
                data.len(),
            )
        };
        check_cuda(rc, "cudaMemcpyAsync H2D")
    }

    #[cfg(feature = "cpu_stub")]
    fn memcpy_h2d_async(&self, _dst: &DeviceBuf, _data: &[u8]) -> Result<()> {
        bail!("cpu_stub")
    }

    #[cfg(not(feature = "cpu_stub"))]
    pub fn graph_has(&self, bucket: usize) -> bool {
        let Ok(b) = i32::try_from(bucket) else {
            return false;
        };
        unsafe { raw::sg_graph_has(self.ctx, b) != 0 }
    }

    #[cfg(feature = "cpu_stub")]
    pub fn graph_has(&self, _bucket: usize) -> bool {
        false
    }

    #[cfg(not(feature = "cpu_stub"))]
    pub fn graph_begin_capture(&self) -> Result<()> {
        let rc = unsafe { raw::sg_graph_begin_capture(self.ctx) };
        check_cuda(rc, "cudaStreamBeginCapture")
    }

    #[cfg(feature = "cpu_stub")]
    pub fn graph_begin_capture(&self) -> Result<()> {
        bail!("cpu_stub")
    }

    #[cfg(not(feature = "cpu_stub"))]
    pub fn graph_end_capture(&self, bucket: usize) -> Result<()> {
        let rc = unsafe { raw::sg_graph_end_capture(self.ctx, to_i32(bucket, "bucket")?) };
        check_cuda(rc, "cudaStreamEndCapture")
    }

    #[cfg(feature = "cpu_stub")]
    pub fn graph_end_capture(&self, _bucket: usize) -> Result<()> {
        bail!("cpu_stub")
    }

    #[cfg(not(feature = "cpu_stub"))]
    pub fn graph_abort_capture(&self) {
        unsafe { raw::sg_graph_abort_capture(self.ctx) };
    }

    #[cfg(feature = "cpu_stub")]
    pub fn graph_abort_capture(&self) {}

    #[cfg(not(feature = "cpu_stub"))]
    pub fn graph_launch(&self, bucket: usize) -> Result<()> {
        let rc = unsafe { raw::sg_graph_launch(self.ctx, to_i32(bucket, "bucket")?) };
        check_cuda(rc, "cudaGraphLaunch")
    }

    #[cfg(feature = "cpu_stub")]
    pub fn graph_launch(&self, _bucket: usize) -> Result<()> {
        bail!("cpu_stub")
    }

    #[cfg(not(feature = "cpu_stub"))]
    #[allow(clippy::too_many_arguments)]
    pub fn quant_bf16_to_fp8(
        &self,
        x_bf16: &DeviceBuf,
        d_absmax_bits: &DeviceBuf,
        out_fp8: &DeviceBuf,
        out_act_scale: &DeviceBuf,
        d_seq_len: Option<&DeviceBuf>,
        seq_len: usize,
        m_pad: usize,
        in_dim: usize,
        source: QuantSource,
        input_scale: f32,
    ) -> Result<()> {
        if let Some(ds) = d_seq_len {
            check_buf_bytes(ds, 4, "qfp8.d_seq_len")?;
        }
        let bytes = if source == QuantSource::GateUp { 4 } else { 2 };
        check_buf_bytes(x_bf16, checked_mul3(m_pad, in_dim, bytes)?, "qfp8.x")?;
        check_buf_bytes(d_absmax_bits, 4, "qfp8.absmax")?;
        check_buf_bytes(out_fp8, checked_mul2(m_pad, in_dim)?, "qfp8.out")?;
        check_buf_bytes(out_act_scale, 4, "qfp8.scale")?;
        let rc = unsafe {
            raw::sg_quant_bf16_to_fp8(
                self.ctx,
                x_bf16.as_ptr(),
                d_absmax_bits.as_mut_ptr(),
                out_fp8.as_mut_ptr(),
                out_act_scale.as_mut_ptr(),
                d_seq_len.map_or(std::ptr::null(), |b| b.as_ptr()),
                to_i32(seq_len, "seq_len")?,
                to_i32(m_pad, "m_pad")?,
                to_i32(in_dim, "in_dim")?,
                source as i32,
                input_scale,
            )
        };
        check_cuda(rc, "sg_quant_bf16_to_fp8")
    }

    #[cfg(feature = "cpu_stub")]
    #[allow(clippy::too_many_arguments)]
    pub fn quant_bf16_to_fp8(
        &self,
        _: &DeviceBuf,
        _: &DeviceBuf,
        _: &DeviceBuf,
        _: &DeviceBuf,
        _: Option<&DeviceBuf>,
        _: usize,
        _: usize,
        _: usize,
        _: QuantSource,
        _: f32,
    ) -> Result<()> {
        bail!("cpu_stub")
    }

    #[cfg(not(feature = "cpu_stub"))]
    #[allow(clippy::too_many_arguments)]
    pub fn quant_bf16_to_nvfp4(
        &self,
        x_bf16: &DeviceBuf,
        d_absmax_bits: &DeviceBuf,
        out_fp4: &DeviceBuf,
        out_scales_sw: &DeviceBuf,
        out_act_scale_2: &DeviceBuf,
        d_seq_len: Option<&DeviceBuf>,
        seq_len: usize,
        m_pad: usize,
        in_dim: usize,
        source: QuantSource,
        input_scale: f32,
    ) -> Result<()> {
        if seq_len == 0
            || m_pad < seq_len
            || !m_pad.is_multiple_of(128)
            || in_dim < 64
            || !in_dim.is_multiple_of(64)
        {
            bail!(
                "Invalid NVFP4 quant dims: seq_len={}, m_pad={} (%128), in_dim={} (%64, >=64)",
                seq_len,
                m_pad,
                in_dim
            );
        }
        if let Some(ds) = d_seq_len {
            check_buf_bytes(ds, 4, "qfp4.d_seq_len")?;
        }
        let k_blocks_pad = ((in_dim / 16) + 3) & !3;
        let bytes = if source == QuantSource::GateUp { 4 } else { 2 };
        check_buf_bytes(x_bf16, checked_mul3(m_pad, in_dim, bytes)?, "qfp4.x")?;
        check_buf_bytes(d_absmax_bits, 4, "qfp4.absmax")?;
        check_buf_bytes(out_fp4, checked_mul2(m_pad, in_dim / 2)?, "qfp4.out")?;
        check_buf_bytes(
            out_scales_sw,
            checked_mul2(m_pad, k_blocks_pad)?,
            "qfp4.scales",
        )?;
        check_buf_bytes(out_act_scale_2, 4, "qfp4.scale2")?;
        let rc = unsafe {
            raw::sg_quant_bf16_to_nvfp4(
                self.ctx,
                x_bf16.as_ptr(),
                d_absmax_bits.as_mut_ptr(),
                out_fp4.as_mut_ptr(),
                out_scales_sw.as_mut_ptr(),
                out_act_scale_2.as_mut_ptr(),
                d_seq_len.map_or(std::ptr::null(), |b| b.as_ptr()),
                to_i32(seq_len, "seq_len")?,
                to_i32(m_pad, "m_pad")?,
                to_i32(in_dim, "in_dim")?,
                source as i32,
                input_scale,
            )
        };
        check_cuda(rc, "sg_quant_bf16_to_nvfp4")
    }

    #[cfg(feature = "cpu_stub")]
    #[allow(clippy::too_many_arguments)]
    pub fn quant_bf16_to_nvfp4(
        &self,
        _: &DeviceBuf,
        _: &DeviceBuf,
        _: &DeviceBuf,
        _: &DeviceBuf,
        _: &DeviceBuf,
        _: Option<&DeviceBuf>,
        _: usize,
        _: usize,
        _: usize,
        _: QuantSource,
        _: f32,
    ) -> Result<()> {
        bail!("cpu_stub")
    }

    #[cfg(not(feature = "cpu_stub"))]
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_fp8_lt(
        &self,
        a_fp8: &DeviceBuf,
        d_act_scale: &DeviceBuf,
        b_fp8: &DeviceBuf,
        d_weight_scale: &DeviceBuf,
        c_bf16: &DeviceBuf,
        m_pad: usize,
        n: usize,
        k: usize,
        workspace: &DeviceBuf,
    ) -> Result<()> {
        if m_pad == 0
            || n == 0
            || k == 0
            || !m_pad.is_multiple_of(16)
            || !n.is_multiple_of(8)
            || !k.is_multiple_of(16)
        {
            bail!(
                "Invalid FP8 GEMM alignment: m_pad={} (%16), n={} (%8), k={} (%16)",
                m_pad,
                n,
                k
            );
        }
        check_buf_bytes(a_fp8, checked_mul2(m_pad, k)?, "fp8.a")?;
        check_buf_bytes(d_act_scale, 4, "fp8.sa")?;
        check_buf_bytes(b_fp8, checked_mul2(n, k)?, "fp8.b")?;
        check_buf_bytes(d_weight_scale, 4, "fp8.sb")?;
        check_buf_bytes(c_bf16, checked_mul3(m_pad, n, 2)?, "fp8.c")?;
        let rc = unsafe {
            raw::sg_gemm_fp8_lt(
                self.ctx,
                a_fp8.as_ptr(),
                d_act_scale.as_ptr(),
                b_fp8.as_ptr(),
                d_weight_scale.as_ptr(),
                c_bf16.as_mut_ptr(),
                to_i32(m_pad, "m_pad")?,
                to_i32(n, "n")?,
                to_i32(k, "k")?,
                workspace.as_mut_ptr(),
                workspace.bytes(),
            )
        };
        check_cuda(rc, "sg_gemm_fp8_lt")
    }

    #[cfg(feature = "cpu_stub")]
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_fp8_lt(
        &self,
        _: &DeviceBuf,
        _: &DeviceBuf,
        _: &DeviceBuf,
        _: &DeviceBuf,
        _: &DeviceBuf,
        _: usize,
        _: usize,
        _: usize,
        _: &DeviceBuf,
    ) -> Result<()> {
        bail!("cpu_stub")
    }

    #[cfg(not(feature = "cpu_stub"))]
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_nvfp4_lt(
        &self,
        a_fp4: &DeviceBuf,
        a_scales_sw: &DeviceBuf,
        d_act_scale_2: &DeviceBuf,
        b_fp4: &DeviceBuf,
        b_scales_sw: &DeviceBuf,
        weight_scale_2: f32,
        d_alpha_beta: &DeviceBuf,
        c_bf16: &DeviceBuf,
        m_pad: usize,
        n: usize,
        k: usize,
        workspace: &DeviceBuf,
    ) -> Result<()> {
        if m_pad == 0
            || n == 0
            || k < 64
            || !m_pad.is_multiple_of(64)
            || !n.is_multiple_of(128)
            || !k.is_multiple_of(64)
        {
            bail!(
                "Invalid NVFP4 GEMM alignment: m_pad={} (%64), n={} (%128), k={} (%64, >=64)",
                m_pad,
                n,
                k
            );
        }
        let k_blocks_pad = ((k / 16) + 3) & !3;
        check_buf_bytes(a_fp4, checked_mul2(m_pad, k / 2)?, "fp4.a")?;
        check_buf_bytes(
            a_scales_sw,
            checked_mul3(m_pad.div_ceil(128), 128, k_blocks_pad)?,
            "fp4.sa",
        )?;
        check_buf_bytes(d_act_scale_2, 4, "fp4.sa2")?;
        check_buf_bytes(b_fp4, checked_mul2(n, k / 2)?, "fp4.b")?;
        check_buf_bytes(b_scales_sw, checked_mul2(n, k_blocks_pad)?, "fp4.sb")?;
        check_buf_bytes(d_alpha_beta, 8, "fp4.alpha_beta")?;
        check_buf_bytes(c_bf16, checked_mul3(m_pad, n, 2)?, "fp4.c")?;
        let rc = unsafe {
            raw::sg_gemm_nvfp4_lt(
                self.ctx,
                a_fp4.as_ptr(),
                a_scales_sw.as_ptr(),
                d_act_scale_2.as_ptr(),
                b_fp4.as_ptr(),
                b_scales_sw.as_ptr(),
                weight_scale_2,
                d_alpha_beta.as_mut_ptr(),
                c_bf16.as_mut_ptr(),
                to_i32(m_pad, "m_pad")?,
                to_i32(n, "n")?,
                to_i32(k, "k")?,
                workspace.as_mut_ptr(),
                workspace.bytes(),
            )
        };
        check_cuda(rc, "sg_gemm_nvfp4_lt")
    }

    #[cfg(feature = "cpu_stub")]
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_nvfp4_lt(
        &self,
        _: &DeviceBuf,
        _: &DeviceBuf,
        _: &DeviceBuf,
        _: &DeviceBuf,
        _: &DeviceBuf,
        _: f32,
        _: &DeviceBuf,
        _: &DeviceBuf,
        _: usize,
        _: usize,
        _: usize,
        _: &DeviceBuf,
    ) -> Result<()> {
        bail!("cpu_stub")
    }

    #[cfg(not(feature = "cpu_stub"))]
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_quant_4096(
        &self,
        x: &DeviceBuf,
        delta: Option<&DeviceBuf>,
        w: &DeviceBuf,
        out: &DeviceBuf,
        scales: Option<&DeviceBuf>,
        out_scale: &DeviceBuf,
        d_seq_len: Option<&DeviceBuf>,
        grid_rows: usize,
        m_pad: usize,
        eps: f32,
        input_scale: f32,
    ) -> Result<()> {
        if grid_rows == 0 || m_pad < grid_rows || !m_pad.is_multiple_of(128) {
            bail!("invalid row counts for fused normalization");
        }
        let buffers = [
            Some(x),
            delta,
            Some(w),
            Some(out),
            scales,
            Some(out_scale),
            d_seq_len,
        ];
        for (i, buf) in buffers.iter().enumerate() {
            if let Some(buf) = buf {
                if buffers[..i]
                    .iter()
                    .flatten()
                    .any(|b| b.as_ptr() == buf.as_ptr())
                {
                    bail!("fused normalization buffers must not alias");
                }
            }
        }
        let act_bytes = checked_mul2(grid_rows, 4096 * 2)?;
        check_buf_bytes(x, act_bytes, "norm_quant.x")?;
        if let Some(d) = delta {
            check_buf_bytes(d, act_bytes, "norm_quant.delta")?;
        }
        check_buf_bytes(w, 4096 * 2, "norm_quant.w")?;
        if let Some(ds) = d_seq_len {
            check_buf_bytes(ds, 4, "norm_quant.d_seq_len")?;
        }
        if let Some(sw) = scales {
            check_buf_bytes(sw, checked_mul2(m_pad, 256)?, "norm_quant.scales")?;
        }
        let width = if scales.is_some() { 2048 } else { 4096 };
        check_buf_bytes(out, checked_mul2(m_pad, width)?, "norm_quant.out")?;
        check_buf_bytes(out_scale, 4, "norm_quant.scale")?;
        let rc = unsafe {
            raw::sg_rmsnorm_quant_4096(
                self.ctx,
                x.as_mut_ptr(),
                delta.map_or(std::ptr::null(), |b| b.as_ptr()),
                w.as_ptr(),
                out.as_mut_ptr(),
                scales.map_or(std::ptr::null_mut(), |b| b.as_mut_ptr()),
                out_scale.as_mut_ptr(),
                d_seq_len.map_or(std::ptr::null(), |b| b.as_ptr()),
                to_i32(grid_rows, "grid_rows")?,
                to_i32(m_pad, "m_pad")?,
                eps,
                input_scale,
            )
        };
        check_cuda(rc, "sg_rmsnorm_quant_4096")
    }

    #[cfg(feature = "cpu_stub")]
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_quant_4096(
        &self,
        _: &DeviceBuf,
        _: Option<&DeviceBuf>,
        _: &DeviceBuf,
        _: &DeviceBuf,
        _: Option<&DeviceBuf>,
        _: &DeviceBuf,
        _: Option<&DeviceBuf>,
        _: usize,
        _: usize,
        _: f32,
        _: f32,
    ) -> Result<()> {
        bail!("cpu_stub")
    }

    #[cfg(not(feature = "cpu_stub"))]
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_fused_bf16(
        &self,
        x: &DeviceBuf,
        delta: Option<&DeviceBuf>,
        w: &DeviceBuf,
        out: &DeviceBuf,
        out_absmax_bits: Option<&DeviceBuf>,
        d_seq_len: Option<&DeviceBuf>,
        grid_rows: usize,
        hidden_size: usize,
        eps: f32,
    ) -> Result<()> {
        if x.as_ptr() == out.as_ptr() {
            bail!("rmsnorm_fused_bf16 x and out must not alias");
        }
        if let Some(d) = delta {
            if d.as_ptr() == x.as_ptr() {
                bail!("rmsnorm_fused_bf16 delta and x must not alias");
            }
        }
        if let Some(ds) = d_seq_len {
            check_buf_bytes(ds, 4, "rmsnorm.d_seq_len")?;
        }
        if let Some(am) = out_absmax_bits {
            check_buf_bytes(am, 4, "rmsnorm.absmax")?;
        }
        let act_bytes = checked_mul3(grid_rows, hidden_size, 2)?;
        check_buf_bytes(x, act_bytes, "rmsnorm.x")?;
        if let Some(d) = delta {
            check_buf_bytes(d, act_bytes, "rmsnorm.delta")?;
        }
        check_buf_bytes(w, checked_mul2(hidden_size, 2)?, "rmsnorm.w")?;
        check_buf_bytes(out, act_bytes, "rmsnorm.out")?;
        let rc = unsafe {
            raw::sg_rmsnorm_fused_bf16(
                self.ctx,
                x.as_mut_ptr(),
                delta.map_or(std::ptr::null(), |b| b.as_ptr()),
                w.as_ptr(),
                out.as_mut_ptr(),
                out_absmax_bits.map_or(std::ptr::null_mut(), |b| b.as_mut_ptr()),
                d_seq_len.map_or(std::ptr::null(), |b| b.as_ptr()),
                to_i32(grid_rows, "grid_rows")?,
                to_i32(hidden_size, "hidden_size")?,
                eps,
            )
        };
        check_cuda(rc, "sg_rmsnorm_fused_bf16")
    }

    #[cfg(feature = "cpu_stub")]
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_fused_bf16(
        &self,
        _: &DeviceBuf,
        _: Option<&DeviceBuf>,
        _: &DeviceBuf,
        _: &DeviceBuf,
        _: Option<&DeviceBuf>,
        _: Option<&DeviceBuf>,
        _: usize,
        _: usize,
        _: f32,
    ) -> Result<()> {
        bail!("cpu_stub")
    }

    #[cfg(not(feature = "cpu_stub"))]
    #[allow(clippy::too_many_arguments)]
    pub fn split_qkv_yarn_rope_l4(
        &self,
        qkv: &DeviceBuf,
        q_out: &DeviceBuf,
        k_out: &DeviceBuf,
        v_out: &DeviceBuf,
        inv_freq: &DeviceBuf,
        d_pos_ids: Option<&DeviceBuf>,
        d_seq_len: Option<&DeviceBuf>,
        grid_rows: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        mscale: f32,
        l4_beta: f32,
        orig_max_pos: f32,
    ) -> Result<()> {
        if head_dim == 0 || !head_dim.is_multiple_of(2) {
            bail!("Invalid RoPE head_dim {}", head_dim);
        }
        if qkv.as_ptr() == q_out.as_ptr()
            || qkv.as_ptr() == k_out.as_ptr()
            || qkv.as_ptr() == v_out.as_ptr()
            || q_out.as_ptr() == k_out.as_ptr()
            || q_out.as_ptr() == v_out.as_ptr()
            || k_out.as_ptr() == v_out.as_ptr()
        {
            bail!("split_qkv_yarn_rope_l4 buffers (qkv, q_out, k_out, v_out) must not alias");
        }
        if let Some(dp) = d_pos_ids {
            check_buf_bytes(dp, checked_mul2(grid_rows, 4)?, "split_rope.d_pos_ids")?;
        }
        if let Some(ds) = d_seq_len {
            check_buf_bytes(ds, 4, "split_rope.d_seq_len")?;
        }
        let q_dim = checked_mul2(num_q_heads, head_dim)?;
        let kv_dim = checked_mul2(num_kv_heads, head_dim)?;
        let qkv_dim = q_dim
            .checked_add(checked_mul2(kv_dim, 2)?)
            .ok_or_else(|| anyhow::anyhow!("qkv_dim overflow"))?;
        check_buf_bytes(qkv, checked_mul3(grid_rows, qkv_dim, 2)?, "split_rope.qkv")?;
        check_buf_bytes(
            q_out,
            checked_mul3(grid_rows, q_dim, 2)?,
            "split_rope.q_out",
        )?;
        check_buf_bytes(
            k_out,
            checked_mul3(grid_rows, kv_dim, 2)?,
            "split_rope.k_out",
        )?;
        check_buf_bytes(
            v_out,
            checked_mul3(grid_rows, kv_dim, 2)?,
            "split_rope.v_out",
        )?;
        check_buf_bytes(
            inv_freq,
            checked_mul2(head_dim / 2, 4)?,
            "split_rope.inv_freq",
        )?;
        let rc = unsafe {
            raw::sg_split_qkv_yarn_rope_l4(
                self.ctx,
                qkv.as_ptr(),
                q_out.as_mut_ptr(),
                k_out.as_mut_ptr(),
                v_out.as_mut_ptr(),
                inv_freq.as_ptr() as *const f32,
                d_pos_ids.map_or(std::ptr::null(), |b| b.as_ptr()),
                d_seq_len.map_or(std::ptr::null(), |b| b.as_ptr()),
                to_i32(grid_rows, "grid_rows")?,
                to_i32(num_q_heads, "num_q_heads")?,
                to_i32(num_kv_heads, "num_kv_heads")?,
                to_i32(head_dim, "head_dim")?,
                mscale,
                l4_beta,
                orig_max_pos,
            )
        };
        check_cuda(rc, "sg_split_qkv_yarn_rope_l4")
    }

    #[cfg(feature = "cpu_stub")]
    #[allow(clippy::too_many_arguments)]
    pub fn split_qkv_yarn_rope_l4(
        &self,
        _: &DeviceBuf,
        _: &DeviceBuf,
        _: &DeviceBuf,
        _: &DeviceBuf,
        _: &DeviceBuf,
        _: Option<&DeviceBuf>,
        _: Option<&DeviceBuf>,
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
    pub fn yarn_rope_l4(
        &self,
        q: &DeviceBuf,
        k: &DeviceBuf,
        inv_freq: &DeviceBuf,
        d_pos_ids: Option<&DeviceBuf>,
        d_seq_len: Option<&DeviceBuf>,
        grid_rows: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        mscale: f32,
        l4_beta: f32,
        orig_max_pos: f32,
    ) -> Result<()> {
        if head_dim == 0 || !head_dim.is_multiple_of(2) {
            bail!("Invalid RoPE head_dim {}", head_dim);
        }
        if let Some(dp) = d_pos_ids {
            check_buf_bytes(dp, checked_mul2(grid_rows, 4)?, "rope.d_pos_ids")?;
        }
        if let Some(ds) = d_seq_len {
            check_buf_bytes(ds, 4, "rope.d_seq_len")?;
        }
        let q_bytes = checked_mul3(grid_rows, checked_mul2(num_q_heads, head_dim)?, 2)?;
        let k_bytes = checked_mul3(grid_rows, checked_mul2(num_kv_heads, head_dim)?, 2)?;
        check_buf_bytes(q, q_bytes, "rope.q")?;
        check_buf_bytes(k, k_bytes, "rope.k")?;
        check_buf_bytes(inv_freq, checked_mul2(head_dim / 2, 4)?, "rope.inv_freq")?;
        let rc = unsafe {
            raw::sg_yarn_rope_l4(
                self.ctx,
                q.as_mut_ptr(),
                k.as_mut_ptr(),
                inv_freq.as_ptr() as *const f32,
                d_pos_ids.map_or(std::ptr::null(), |b| b.as_ptr()),
                d_seq_len.map_or(std::ptr::null(), |b| b.as_ptr()),
                to_i32(grid_rows, "grid_rows")?,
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
        _: Option<&DeviceBuf>,
        _: Option<&DeviceBuf>,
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
        d_seq_offsets: Option<&DeviceBuf>,
        d_tile_seq_idx: Option<&DeviceBuf>,
        d_tile_q_offset: Option<&DeviceBuf>,
        num_q_tiles: usize,
        total_rows: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        sm_scale: f32,
        readout: Option<(&DeviceBuf, &DeviceBuf, usize)>,
    ) -> Result<()> {
        if d_tile_seq_idx.is_some() != d_tile_q_offset.is_some() {
            bail!("d_tile_seq_idx and d_tile_q_offset must both be Some or both None");
        }
        if d_tile_seq_idx.is_some() && d_seq_offsets.is_none() {
            bail!("varlen attention requires d_seq_offsets");
        }
        let count = readout.map_or(0, |(_, _, count)| count);
        if let Some((_, _, n)) = readout {
            if n == 0 || n > total_rows || (n > 1 && d_seq_offsets.is_none()) {
                bail!("Invalid attention readout count: {n}");
            }
        }
        if let Some(dso) = d_seq_offsets {
            let entries = count
                .max(1)
                .checked_add(1)
                .ok_or_else(|| anyhow::anyhow!("too many readouts"))?;
            check_buf_bytes(dso, checked_mul2(entries, 4)?, "attn.d_seq_offsets")?;
        }
        if let Some(dts) = d_tile_seq_idx {
            check_buf_bytes(dts, checked_mul2(num_q_tiles, 4)?, "attn.d_tile_seq_idx")?;
        }
        if let Some(dtq) = d_tile_q_offset {
            check_buf_bytes(dtq, checked_mul2(num_q_tiles, 4)?, "attn.d_tile_q_offset")?;
        }
        let q_bytes = checked_mul3(total_rows, checked_mul2(num_q_heads, 128)?, 2)?;
        let kv_bytes = checked_mul3(total_rows, checked_mul2(num_kv_heads, 128)?, 2)?;
        if let Some((residual, gathered, n)) = readout {
            check_buf_bytes(residual, q_bytes, "attn.residual")?;
            let bytes = checked_mul3(n, checked_mul2(num_q_heads, 128)?, 2)?;
            check_buf_bytes(gathered, bytes, "attn.gathered")?;
        }
        check_buf_bytes(q, q_bytes, "attn.q")?;
        check_buf_bytes(k, kv_bytes, "attn.k")?;
        check_buf_bytes(v, kv_bytes, "attn.v")?;
        check_buf_bytes(out, q_bytes, "attn.out")?;
        let rc = unsafe {
            raw::sg_bidirectional_flash_attn(
                self.ctx,
                q.as_ptr(),
                k.as_ptr(),
                v.as_ptr(),
                out.as_mut_ptr(),
                d_seq_offsets.map_or(std::ptr::null(), |b| b.as_ptr()),
                d_tile_seq_idx.map_or(std::ptr::null(), |b| b.as_ptr()),
                d_tile_q_offset.map_or(std::ptr::null(), |b| b.as_ptr()),
                to_i32(num_q_tiles, "num_q_tiles")?,
                to_i32(total_rows, "total_rows")?,
                to_i32(num_q_heads, "num_q_heads")?,
                to_i32(num_kv_heads, "num_kv_heads")?,
                sm_scale,
                readout.map_or(std::ptr::null(), |(src, _, _)| src.as_ptr()),
                readout.map_or(std::ptr::null_mut(), |(_, dst, _)| dst.as_mut_ptr()),
                to_i32(count, "readouts")?,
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
        _: Option<&DeviceBuf>,
        _: Option<&DeviceBuf>,
        _: Option<&DeviceBuf>,
        _: usize,
        _: usize,
        _: usize,
        _: usize,
        _: f32,
        _: Option<(&DeviceBuf, &DeviceBuf, usize)>,
    ) -> Result<()> {
        bail!("cpu_stub")
    }

    #[cfg(not(feature = "cpu_stub"))]
    #[allow(clippy::too_many_arguments)]
    pub fn swiglu_bf16(
        &self,
        gate: &DeviceBuf,
        up: &DeviceBuf,
        out: &DeviceBuf,
        d_seq_len: Option<&DeviceBuf>,
        grid_rows: usize,
        dim: usize,
    ) -> Result<()> {
        if let Some(ds) = d_seq_len {
            check_buf_bytes(ds, 4, "swiglu.d_seq_len")?;
        }
        let req = checked_mul3(grid_rows, dim, 2)?;
        check_buf_bytes(gate, req, "swiglu.gate")?;
        check_buf_bytes(up, req, "swiglu.up")?;
        check_buf_bytes(out, req, "swiglu.out")?;
        let rc = unsafe {
            raw::sg_swiglu_bf16(
                self.ctx,
                gate.as_ptr(),
                up.as_ptr(),
                out.as_mut_ptr(),
                d_seq_len.map_or(std::ptr::null(), |b| b.as_ptr()),
                to_i32(grid_rows, "grid_rows")?,
                to_i32(dim, "dim")?,
            )
        };
        check_cuda(rc, "sg_swiglu_bf16")
    }

    #[cfg(feature = "cpu_stub")]
    #[allow(clippy::too_many_arguments)]
    pub fn swiglu_bf16(
        &self,
        _: &DeviceBuf,
        _: &DeviceBuf,
        _: &DeviceBuf,
        _: Option<&DeviceBuf>,
        _: usize,
        _: usize,
    ) -> Result<()> {
        bail!("cpu_stub")
    }

    #[cfg(not(feature = "cpu_stub"))]
    #[allow(clippy::too_many_arguments)]
    pub fn swiglu_interleaved_absmax_bf16(
        &self,
        gate_up: &DeviceBuf,
        out: &DeviceBuf,
        out_absmax_bits: Option<&DeviceBuf>,
        d_seq_len: Option<&DeviceBuf>,
        grid_rows: usize,
        dim: usize,
    ) -> Result<()> {
        if gate_up.as_ptr() == out.as_ptr() {
            bail!("swiglu_interleaved_absmax_bf16 gate_up and out must not alias");
        }
        if let Some(ds) = d_seq_len {
            check_buf_bytes(ds, 4, "swiglu_inter.d_seq_len")?;
        }
        if let Some(am) = out_absmax_bits {
            check_buf_bytes(am, 4, "swiglu_inter.absmax")?;
        }
        let out_req = checked_mul3(grid_rows, dim, 2)?;
        let in_req = checked_mul2(out_req, 2)?;
        check_buf_bytes(gate_up, in_req, "swiglu_inter.gate_up")?;
        check_buf_bytes(out, out_req, "swiglu_inter.out")?;
        let rc = unsafe {
            raw::sg_swiglu_interleaved_absmax_bf16(
                self.ctx,
                gate_up.as_ptr(),
                out.as_mut_ptr(),
                out_absmax_bits.map_or(std::ptr::null_mut(), |b| b.as_mut_ptr()),
                d_seq_len.map_or(std::ptr::null(), |b| b.as_ptr()),
                to_i32(grid_rows, "grid_rows")?,
                to_i32(dim, "dim")?,
            )
        };
        check_cuda(rc, "sg_swiglu_interleaved_absmax_bf16")
    }

    #[cfg(feature = "cpu_stub")]
    #[allow(clippy::too_many_arguments)]
    pub fn swiglu_interleaved_absmax_bf16(
        &self,
        _: &DeviceBuf,
        _: &DeviceBuf,
        _: Option<&DeviceBuf>,
        _: Option<&DeviceBuf>,
        _: usize,
        _: usize,
    ) -> Result<()> {
        bail!("cpu_stub")
    }

    #[cfg(not(feature = "cpu_stub"))]
    #[allow(dead_code)]
    pub fn residual_add_bf16(
        &self,
        dst: &DeviceBuf,
        src: &DeviceBuf,
        d_seq_len: Option<&DeviceBuf>,
        grid_rows: usize,
        dim: usize,
    ) -> Result<()> {
        if let Some(ds) = d_seq_len {
            check_buf_bytes(ds, 4, "residual.d_seq_len")?;
        }
        let req = checked_mul3(grid_rows, dim, 2)?;
        check_buf_bytes(dst, req, "residual.dst")?;
        check_buf_bytes(src, req, "residual.src")?;
        let rc = unsafe {
            raw::sg_residual_add_bf16(
                self.ctx,
                dst.as_mut_ptr(),
                src.as_ptr(),
                d_seq_len.map_or(std::ptr::null(), |b| b.as_ptr()),
                to_i32(grid_rows, "grid_rows")?,
                to_i32(dim, "dim")?,
            )
        };
        check_cuda(rc, "sg_residual_add_bf16")
    }

    #[cfg(feature = "cpu_stub")]
    #[allow(dead_code)]
    pub fn residual_add_bf16(
        &self,
        _: &DeviceBuf,
        _: &DeviceBuf,
        _: Option<&DeviceBuf>,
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
            raw::sg_cuda_destroy(self.ctx);
        }
    }
}

#[cfg(all(test, not(feature = "cpu_stub")))]
#[test]
#[ignore = "requires a Blackwell GPU"]
fn upload_scope_drains_on_error() -> Result<()> {
    let cuda = CudaContext::new(Attention::Auto)?;
    let buffer = DeviceBuf::alloc(1024 * 1024)?;
    for case in 0..3 {
        let mut src = vec![case + 1; buffer.bytes()];
        let result = match case {
            0 => cuda.with_uploads(&[(&buffer, &src)], || Ok(())),
            1 => cuda.with_uploads(&[(&buffer, &src)], || bail!("dispatch failed")),
            _ => {
                let too_big = vec![0; buffer.bytes() + 1];
                cuda.with_uploads(&[(&buffer, &src), (&buffer, &too_big)], || {
                    panic!("invalid upload must prevent dispatch")
                })
            }
        };
        assert_eq!(result.is_ok(), case == 0);
        // Reuse the source immediately after either a success or a failure.
        src.fill(0);
        let mut dst = vec![0; buffer.bytes()];
        buffer.copy_slice_to_host(0, &mut dst)?;
        assert!(dst.iter().all(|v| *v == case + 1));
    }
    Ok(())
}
