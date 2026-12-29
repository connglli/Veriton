// Upstream Triton compiler pass test: test/TritonGPU/optimize-locality.mlir (chunk 5)
// Verifies --passes=tritongpu-optimize-thread-locality,canonicalize preserves semantics (1 functions verified).
// PASSES: tritongpu-optimize-thread-locality,canonicalize
// TEST-ARGS: --unroll=4
#blocked = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [32, 1], warpsPerCTA = [1, 1], order = [1, 0]}>
#slice = #ttg.slice<{dim = 1, parent = #blocked}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @reduce_outside_accumulator_loop(%input: tensor<32x2x!tt.ptr<f32>, #blocked>, %output: tensor<32x!tt.ptr<f32>, #slice>, %count: i32) {
    %zero = arith.constant dense<0.000000e+00> : tensor<32xf32, #slice>
    %start = arith.constant 0 : i32
    %step = arith.constant 1 : i32
    scf.for %index = %start to %count step %step : i32 {
      %values = tt.load %input : tensor<32x2x!tt.ptr<f32>, #blocked>
      %reduced = "tt.reduce"(%values) <{axis = 1 : i32}> ({
      ^bb0(%left: f32, %right: f32):
        %sum = arith.addf %left, %right : f32
        tt.reduce.return %sum : f32
      }) : (tensor<32x2xf32, #blocked>) -> tensor<32xf32, #slice>
      %result = scf.for %inner = %start to %count step %step iter_args(%accumulator = %zero) -> (tensor<32xf32, #slice>) : i32 {
        %updated = arith.addf %accumulator, %reduced : tensor<32xf32, #slice>
        scf.yield %updated : tensor<32xf32, #slice>
      }
      tt.store %output, %result : tensor<32x!tt.ptr<f32>, #slice>
    }
    tt.return
  }
}
