// Ported from Alive2: alive-tv/memory/tgt-load-alias.srctgt.ll
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [1], warpsPerCTA = [1], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 1 : i32} {
  tt.func public @src(%p1: !tt.ptr<i64>, %p2: !tt.ptr<i64>) {
    %p3 = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %n0i = tt.load %p1 : !tt.ptr<i64>
    %n0 = tt.int_to_ptr %n0i : i64 -> !tt.ptr<i64>
    %n1 = tt.load %n0 : !tt.ptr<i64>
    %n2i = tt.load %p2 : !tt.ptr<i64>
    %n2 = tt.int_to_ptr %n2i : i64 -> !tt.ptr<i64>
    %n3i = tt.load %n2 : !tt.ptr<i64>
    %n3 = tt.int_to_ptr %n3i : i64 -> !tt.ptr<i64>
    tt.store %n3, %n1 : !tt.ptr<i64>
    %z = arith.constant dense<0> : tensor<1xi64, #blocked>
    ttg.local_store %z, %p3 : tensor<1xi64, #blocked> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    tt.return
  }
  tt.func public @tgt(%p1: !tt.ptr<i64>, %p2: !tt.ptr<i64>) {
    %n0i = tt.load %p1 : !tt.ptr<i64>
    %n0 = tt.int_to_ptr %n0i : i64 -> !tt.ptr<i64>
    %n1 = tt.load %n0 : !tt.ptr<i64>
    %n2i = tt.load %p2 : !tt.ptr<i64>
    %n2 = tt.int_to_ptr %n2i : i64 -> !tt.ptr<i64>
    %n3i = tt.load %n2 : !tt.ptr<i64>
    %n3 = tt.int_to_ptr %n3i : i64 -> !tt.ptr<i64>
    tt.store %n3, %n1 : !tt.ptr<i64>
    tt.return
  }
}
