// Ported from Alive2: alive-tv/memory/load-undef.src.ll
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [1], warpsPerCTA = [1], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 1 : i32} {
  tt.func public @src(%gv: !tt.ptr<i8>, %v: i8) {
    %addr = ttg.local_alloc : () -> !ttg.memdesc<1xi8, #shared, #smem, mutable>
    %sv = tt.splat %v : i8 -> tensor<1xi8, #blocked>
    ttg.local_store %sv, %addr : tensor<1xi8, #blocked> -> !ttg.memdesc<1xi8, #shared, #smem, mutable>
    %l0t = ttg.local_load %addr : !ttg.memdesc<1xi8, #shared, #smem, mutable> -> tensor<1xi8, #blocked>
    %l0 = tt.unsplat %l0t : tensor<1xi8, #blocked>
    %c1 = arith.constant 1 : i8
    %cmp = arith.cmpi eq, %l0, %c1 : i8
    scf.if %cmp {
      %l1t = ttg.local_load %addr : !ttg.memdesc<1xi8, #shared, #smem, mutable> -> tensor<1xi8, #blocked>
      %l1 = tt.unsplat %l1t : tensor<1xi8, #blocked>
      tt.store %gv, %l1 : !tt.ptr<i8>
      scf.yield
    }
    tt.return
  }
  tt.func public @tgt(%gv: !tt.ptr<i8>, %v: i8) {
    %c1 = arith.constant 1 : i8
    %cmp = arith.cmpi eq, %v, %c1 : i8
    scf.if %cmp {
      tt.store %gv, %v : !tt.ptr<i8>
      scf.yield
    }
    tt.return
  }
}
