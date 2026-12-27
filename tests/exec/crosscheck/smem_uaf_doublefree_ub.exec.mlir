// Cross-check SMEM conditional use-after-free UB and safe defined execution.
// TEST-ARGS: --check-ub
// CHECK: Status: UB reachable
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [4], warpsPerCTA = [1], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 4 : i32} {
  tt.func public @cond_uaf(%x: tensor<4xi32, #blocked>, %free_early: i1) -> tensor<4xi32, #blocked> {
    %a = ttg.local_alloc %x : (tensor<4xi32, #blocked>) -> !ttg.memdesc<4xi32, #shared, #smem, mutable>
    scf.if %free_early {
      ttg.local_dealloc %a : !ttg.memdesc<4xi32, #shared, #smem, mutable>
      scf.yield
    }
    %v = ttg.local_load %a : !ttg.memdesc<4xi32, #shared, #smem, mutable> -> tensor<4xi32, #blocked>
    tt.return %v : tensor<4xi32, #blocked>
  }
}
