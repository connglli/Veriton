// Ported from Alive2: alive-tv/memory/free-ub-doublefree.src.ll
// Double local_dealloc on the false branch is UB, so it can be replaced by unreachable.
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 1 : i32} {
  tt.func public @src(%c: i1) -> i8 {
    %ptr = ttg.local_alloc : () -> !ttg.memdesc<1xi8, #shared, #smem, mutable>
    %r = scf.if %c -> (i8) {
      ttg.local_dealloc %ptr : !ttg.memdesc<1xi8, #shared, #smem, mutable>
      %z = arith.constant 0 : i8
      scf.yield %z : i8
    } else {
      ttg.local_dealloc %ptr : !ttg.memdesc<1xi8, #shared, #smem, mutable>
      ttg.local_dealloc %ptr : !ttg.memdesc<1xi8, #shared, #smem, mutable>
      %c1 = arith.constant 1 : i8
      scf.yield %c1 : i8
    }
    tt.return %r : i8
  }
  tt.func public @tgt(%c: i1) -> i8 {
    %ptr = ttg.local_alloc : () -> !ttg.memdesc<1xi8, #shared, #smem, mutable>
    %r = scf.if %c -> (i8) {
      ttg.local_dealloc %ptr : !ttg.memdesc<1xi8, #shared, #smem, mutable>
      %z = arith.constant 0 : i8
      scf.yield %z : i8
    } else {
      %f = arith.constant false
      llvm.intr.assume %f : i1
      %u = ub.poison : i8
      scf.yield %u : i8
    }
    tt.return %r : i8
  }
}
