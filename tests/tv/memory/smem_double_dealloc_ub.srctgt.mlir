// Double local_dealloc triggers UB.
// ERROR: Source is more defined than target
// EXPECT-EVAL: CONFIRMED_UB
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [4], warpsPerCTA = [1], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 4 : i32} {
  tt.func public @src(%x: tensor<4xi32, #blocked>) {
    %a = ttg.local_alloc %x : (tensor<4xi32, #blocked>) -> !ttg.memdesc<4xi32, #shared, #smem, mutable>
    ttg.local_dealloc %a : !ttg.memdesc<4xi32, #shared, #smem, mutable>
    tt.return
  }
  tt.func public @tgt(%x: tensor<4xi32, #blocked>) {
    %a = ttg.local_alloc %x : (tensor<4xi32, #blocked>) -> !ttg.memdesc<4xi32, #shared, #smem, mutable>
    ttg.local_dealloc %a : !ttg.memdesc<4xi32, #shared, #smem, mutable>
    ttg.local_dealloc %a : !ttg.memdesc<4xi32, #shared, #smem, mutable>
    tt.return
  }
}
