// Ported from Alive2: alive-tv/memory/free-ub-doublefree-fail.src.ll
// ERROR: Source is more defined than target
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 1 : i32} {
  tt.func public @src() -> i8 {
    %ptr = ttg.local_alloc : () -> !ttg.memdesc<1xi8, #shared, #smem, mutable>
    ttg.local_dealloc %ptr : !ttg.memdesc<1xi8, #shared, #smem, mutable>
    %c1 = arith.constant 1 : i8
    tt.return %c1 : i8
  }
  tt.func public @tgt() -> i8 {
    %ptr = ttg.local_alloc : () -> !ttg.memdesc<1xi8, #shared, #smem, mutable>
    ttg.local_dealloc %ptr : !ttg.memdesc<1xi8, #shared, #smem, mutable>
    ttg.local_dealloc %ptr : !ttg.memdesc<1xi8, #shared, #smem, mutable>
    %c1 = arith.constant 1 : i8
    tt.return %c1 : i8
  }
}
