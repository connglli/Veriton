// Ported from Alive2: alive-tv/memory/disjoint_path_store.srctgt.ll
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [1], warpsPerCTA = [1], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 1 : i32} {
  tt.func public @src(%p: !tt.ptr<i32>, %c: i1) -> i32 {
    %r = scf.if %c -> (i32) {
      %c1 = arith.constant 1 : i32
      scf.yield %c1 : i32
    } else {
      %f = arith.constant false
      llvm.intr.assume %f : i1
      %u = ub.poison : i32
      scf.yield %u : i32
    }
    tt.return %r : i32
  }
  tt.func public @tgt(%p: !tt.ptr<i32>, %c: i1) -> i32 {
    %stack = ttg.local_alloc : () -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
    scf.if %c {
      %c1 = arith.constant dense<1> : tensor<1xi32, #blocked>
      ttg.local_store %c1, %stack : tensor<1xi32, #blocked> -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
      scf.yield
    } else {
      %z = arith.constant 0 : i32
      tt.store %p, %z : !tt.ptr<i32>
      scf.yield
    }
    %vt = ttg.local_load %stack : !ttg.memdesc<1xi32, #shared, #smem, mutable> -> tensor<1xi32, #blocked>
    %v = tt.unsplat %vt : tensor<1xi32, #blocked>
    tt.return %v : i32
  }
}
