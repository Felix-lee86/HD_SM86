//! CUDA 커널 인자 배열 매크로(`kargs!`) — Gemma-4 실행기가 공용으로 쓴다.

macro_rules! kargs {
    ($($a:ident),* $(,)?) => { [$( &$a as *const _ as *mut ::std::ffi::c_void ),*] };
}
pub(crate) use kargs;
