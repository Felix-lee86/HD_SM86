//! Gemma-4 전용 `sm_86` GPU 실행 인프라.
//!
//! - [`cubin_registry`]: 내장/디스크 `sm_86.cubin` 바이트 로더·ELF 검증.
//! - [`driver`]: `libloading` 기반 CUDA Driver API 동적 래퍼와 RAII 자원 관리.
//! - [`arena`]: 디바이스 주소 정렬·아레나 배치 헬퍼.
//! - [`ops_ref`]: BF16/FP16 변환·RMSNorm·RoPE CPU 참조.
//! - [`fitq2_exec`]/[`fitq2_weights`]: FITQ 2.0 공용 SM86 커널·아레나 로더.
//! - [`qwen4_cublas`]/[`qwen4_fitq_gpu`]/[`qwen4_fitq_ref`]/[`qwen4_weights`]: Gemma-4가 재사용하는 공용 선형 투영·FITQ 인프라(3단계에서 중립 이름으로 개명 예정).
//! - [`gemma4_*`]: Gemma-4 전용 가중치·커널·배치·디코드·프리필·DFlash/EAGLE-3·희소 디코드.

pub mod arena;
pub mod cublas_bf16;
pub mod cubin_dir;
pub mod cubin_registry;
pub mod driver;
pub mod fitq2_exec;
pub mod fitq2_weights;
pub mod gemma4_dflash;
pub mod gemma4_eagle3;
pub mod gemma4_mtp;
pub mod gemma4_vision;
pub mod gemma4_gpu_exec;
pub mod gemma4_kernels;
pub mod gemma4_layout;
pub mod gemma4_rope;
pub mod gemma4_weights;
pub mod ops_ref;
pub mod qwen4_cublas;
pub mod qwen4_fitq_gpu;
pub mod qwen4_fitq_ref;
pub mod qwen4_gpu_exec;
pub mod qwen4_weights;

pub use cubin_registry::{
    embedded_cubin, parse_build_manifest, validate_cubin, BUILD_MANIFEST, CubinError,
    ELFCLASS64, ELFDATA2LSB, ELF_HEADER_MIN_LEN, ELF_MAGIC, EM_CUDA,
};
pub use driver::{
    CudaDriver, CudaError, CudaEvent, CudaFunc, CudaGraph, CudaGraphExec, CudaModule,
    CudaResult, CudaStream, DeviceBuf, PinnedBuf, StreamCaptureMode, CU_MEMHOSTALLOC_DEVICEMAP,
    CU_MEMHOSTALLOC_PORTABLE, CU_MEMHOSTALLOC_WRITECOMBINED, CU_STREAM_NON_BLOCKING,
    query_gpu_telemetry, GpuTelemetry, REQUIRED_SYMBOLS,
};
pub use arena::{
    AddressRange, ArenaConfig, ArenaRegions, GenerationArena, WindowKvScratchLayout, DEVICE_ALIGN,
    HOST_ALIGN, WINDOW_ROWS,
};
pub use fitq2_exec::{
    fitq2_a8_scratch_layout, fitq2_b128_epilogue_launch, fitq2_gemv_launch, fitq2_m16_fused_plan,
    fitq2_mma_launch, fitq2_moe_gemv_launch, fitq2_rht_quant_launch, fitq2_select_linear_path,
    fitq2_unpack_s8_launch, Fitq2Kernels, Fitq2LaunchConfig, Fitq2LinearPath, FITQ2_CUBIN_STEM,
    FITQ2_KERNEL_SYMBOLS, SYM_B128_EPILOGUE_F32, SYM_GEMV_F32, SYM_MMA_S8_B128, SYM_MOE_GEMV_F32,
    SYM_RHT_QUANT_BF16, SYM_RHT_QUANT_F32, SYM_UNPACK_S8,
};
pub use fitq2_weights::{
    plan_gpu_slabs, resolve_a8_block_size, Fitq2ArenaIndex, Fitq2ExpertSet, Fitq2GpuArena,
    Fitq2HostEncoding, Fitq2HostTable, Fitq2HostTables, Fitq2PartPlacement, Fitq2ProjBinding,
    Fitq2SlabPlan, Fitq2SlabSummary, FITQ2_GPU_ALIGN,
};
pub use ops_ref::{
    bf16_to_f32, f16_to_f32, f32_to_bf16_rne, f32_to_f16_rne, neox_rope_f16_launch,
    neox_rope_f16_ref, rmsnorm_bf16_launch, rmsnorm_bf16_ref, rmsnorm_to_i8_launch,
    rmsnorm_to_i8_ref, KernelError, KernelLaunch, RMSNORM_BLOCK_THREADS, RMSNORM_SHARED_BYTES,
    ROPE_BLOCK_THREADS, ROPE_DEFAULT_THETA,
};
