// Ported from Alive2: alive-tv/attrs/readonly-fail.srctgt.ll
// ERROR: Source is more defined than target
// Writing to a local SMEM allocation is valid (not UB) and does not modify global memory.
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [1], warpsPerCTA = [1], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 1 : i32} {
  tt.func public @src(%p: !tt.ptr<i8>) -> i8 {
    %a = ttg.local_alloc : () -> !ttg.memdesc<1xi8, #shared, #smem, mutable>
    %z = arith.constant dense<0> : tensor<1xi8, #blocked>
    ttg.local_store %z, %a : tensor<1xi8, #blocked> -> !ttg.memdesc<1xi8, #shared, #smem, mutable>
    %c2 = arith.constant 2 : i8
    tt.return %c2 : i8
  }
  tt.func public @tgt(%p: !tt.ptr<i8>) -> i8 {
    %a = ttg.local_alloc : () -> !ttg.memdesc<1xi8, #shared, #smem, mutable>
    %f = arith.constant false
    llvm.intr.assume %f : i1
    %u = ub.poison : i8
    tt.return %u : i8
  }
}
