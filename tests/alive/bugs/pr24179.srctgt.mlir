// Ported from Alive2: alive-tv/bugs/pr24179.srctgt.ll
// TEST-ARGS: --unroll=2
// ERROR: Target is more poisonous than source
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [1], warpsPerCTA = [1], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 1 : i32} {
  tt.func public @src(%bits: i32) -> i32 {
    %c1 = arith.constant 1 : i32
    %c46 = arith.constant 46 : i32
    %c42 = arith.constant 42 : i32
    %t = ttg.local_alloc : () -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
    %s46 = tt.splat %c46 : i32 -> tensor<1xi32, #blocked>
    %s42 = tt.splat %c42 : i32 -> tensor<1xi32, #blocked>
    cf.br ^loop(%bits : i32)
  ^loop(%b: i32):
    %vt = ttg.local_load %t : !ttg.memdesc<1xi32, #shared, #smem, mutable> -> tensor<1xi32, #blocked>
    %v = tt.unsplat %vt : tensor<1xi32, #blocked>
    %c = arith.trunci %b : i32 to i1
    %bn = arith.shrui %b, %c1 : i32
    ttg.local_store %s46, %t : tensor<1xi32, #blocked> -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
    ttg.local_store %s42, %t : tensor<1xi32, #blocked> -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
    cf.cond_br %c, ^loop(%bn : i32), ^exit(%v : i32)
  ^exit(%ret: i32):
    tt.return %ret : i32
  }
  tt.func public @tgt(%bits: i32) -> i32 {
    %c1 = arith.constant 1 : i32
    %p = ub.poison : i32
    cf.br ^loop(%bits : i32)
  ^loop(%b: i32):
    %c = arith.trunci %b : i32 to i1
    %bn = arith.shrui %b, %c1 : i32
    cf.cond_br %c, ^loop(%bn : i32), ^exit(%p : i32)
  ^exit(%ret: i32):
    tt.return %ret : i32
  }
}
