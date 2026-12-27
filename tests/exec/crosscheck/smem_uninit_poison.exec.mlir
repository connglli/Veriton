// Cross-check SMEM uninitialized read returns poison in both veriton-exec and veriton-eval.
// TEST-ARGS: --check-poison
// CHECK: Status: UB-free
// CHECK: Return poison: reachable
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [4], warpsPerCTA = [1], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 4 : i32} {
  tt.func public @uninit_smem(%write: i1, %x: tensor<4xi32, #blocked>) -> tensor<4xi32, #blocked> {
    %a = ttg.local_alloc : () -> !ttg.memdesc<4xi32, #shared, #smem, mutable>
    scf.if %write {
      ttg.local_store %x, %a : tensor<4xi32, #blocked> -> !ttg.memdesc<4xi32, #shared, #smem, mutable>
      scf.yield
    }
    %v = ttg.local_load %a : !ttg.memdesc<4xi32, #shared, #smem, mutable> -> tensor<4xi32, #blocked>
    tt.return %v : tensor<4xi32, #blocked>
  }
}
