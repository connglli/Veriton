// Upstream Triton compiler pass test: test/TritonGPU/optimize-locality.mlir (chunk 9: maximumf thread locality)
// Verifies --passes=tritongpu-optimize-thread-locality,canonicalize preserves semantics when factoring loop-carried maximumf reduction.
// PASSES: tritongpu-optimize-thread-locality,canonicalize
// TEST-ARGS: --unroll=4
#blocked = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.target" = "cuda:80", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @max_reduce_f16_acc(%p: !tt.ptr<f16>) -> tensor<32xf16, #blocked1> {
    %cst = arith.constant dense<0.000000e+00> : tensor<32xf16, #ttg.slice<{dim = 1, parent = #blocked}>>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %pb = tt.splat %p : !tt.ptr<f16> -> tensor<32x128x!tt.ptr<f16>, #blocked>
    %res = scf.for %i = %c0 to %c1 step %c1 iter_args(%acc = %cst) -> (tensor<32xf16, #ttg.slice<{dim = 1, parent = #blocked}>>) : i32 {
      %iv = tt.splat %i : i32 -> tensor<32x128xi32, #blocked>
      %ptrs = tt.addptr %pb, %iv : tensor<32x128x!tt.ptr<f16>, #blocked>, tensor<32x128xi32, #blocked>
      %cur = tt.load %ptrs : tensor<32x128x!tt.ptr<f16>, #blocked>
      %red = "tt.reduce"(%cur) <{axis = 1 : i32}> ({
      ^bb0(%a: f16, %b: f16):
        %m = arith.maximumf %a, %b : f16
        tt.reduce.return %m : f16
      }) : (tensor<32x128xf16, #blocked>) -> tensor<32xf16, #ttg.slice<{dim = 1, parent = #blocked}>>
      %nxt = arith.maximumf %acc, %red : tensor<32xf16, #ttg.slice<{dim = 1, parent = #blocked}>>
      scf.yield %nxt : tensor<32xf16, #ttg.slice<{dim = 1, parent = #blocked}>>
    }
    %out = ttg.convert_layout %res : tensor<32xf16, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32xf16, #blocked1>
    tt.return %out : tensor<32xf16, #blocked1>
  }
}
