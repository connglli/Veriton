// Upstream Triton compiler pass test: test/TritonGPU/amd/amd-fold-true-cmpi.mlir (chunk 0)
// Verifies --passes=tritonamdgpu-fold-true-cmpi,canonicalize preserves semantics (1 functions verified).
// PASSES: tritonamdgpu-fold-true-cmpi,canonicalize
// TEST-ARGS: --unroll=4
module attributes {"ttg.num-warps" = 4 : i32} {
  tt.func @cmpsle(%arg0: !tt.ptr<f32>) -> i1 {
    %c0 = arith.constant 0 : i32
    %c1024_i32 = arith.constant 1024 : i32
    %cmpsle = arith.cmpi sle, %c0, %c1024_i32 : i32
    tt.return %cmpsle: i1
  }
}
