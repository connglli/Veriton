// Ported from Alive2: alive-tv/memory/alloca-vla.srctgt.ll
// Uninitialized SMEM buffer with slot 2 written to 3: reading slot %a yields 3 (when %a==2)
// or poison (when %a!=2, uninitialized or OOB gather), so returning 3 is a valid refinement.
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [4], warpsPerCTA = [1], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 4 : i32} {
  tt.func public @src(%a: i32) -> tensor<4xi32, #blocked> {
    %buf = ttg.local_alloc : () -> !ttg.memdesc<4xi32, #shared, #smem, mutable>
    %cur = ttg.local_load %buf : !ttg.memdesc<4xi32, #shared, #smem, mutable> -> tensor<4xi32, #blocked>
    %m2 = arith.constant dense<[false, false, true, false]> : tensor<4xi1, #blocked>
    %c3 = arith.constant dense<3> : tensor<4xi32, #blocked>
    %upd = arith.select %m2, %c3, %cur : tensor<4xi1, #blocked>, tensor<4xi32, #blocked>
    ttg.local_store %upd, %buf : tensor<4xi32, #blocked> -> !ttg.memdesc<4xi32, #shared, #smem, mutable>
    %loaded = ttg.local_load %buf : !ttg.memdesc<4xi32, #shared, #smem, mutable> -> tensor<4xi32, #blocked>
    %ia = tt.splat %a : i32 -> tensor<4xi32, #blocked>
    %g = tt.gather %loaded[%ia] {axis = 0 : i32} : (tensor<4xi32, #blocked>, tensor<4xi32, #blocked>) -> tensor<4xi32, #blocked>
    tt.return %g : tensor<4xi32, #blocked>
  }
  tt.func public @tgt(%a: i32) -> tensor<4xi32, #blocked> {
    %c3 = arith.constant dense<3> : tensor<4xi32, #blocked>
    tt.return %c3 : tensor<4xi32, #blocked>
  }
}
