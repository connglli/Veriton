// Deallocating SMEM before pending async copy completes triggers UB.
// ERROR: Source is more defined than target
// EXPECT-EVAL: CONFIRMED_UB
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [4], warpsPerCTA = [1], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 4 : i32} {
  tt.func public @src(%ptrs: tensor<4x!tt.ptr<i32>, #blocked>) {
    %a = ttg.local_alloc : () -> !ttg.memdesc<4xi32, #shared, #smem, mutable>
    %t0 = ttg.async_copy_global_to_local %ptrs, %a : tensor<4x!tt.ptr<i32>, #blocked> -> <4xi32, #shared, #smem, mutable>
    %t1 = ttg.async_commit_group
    %t2 = ttg.async_wait %t1 {num = 0 : i32}
    ttg.local_dealloc %a : !ttg.memdesc<4xi32, #shared, #smem, mutable>
    tt.return
  }
  tt.func public @tgt(%ptrs: tensor<4x!tt.ptr<i32>, #blocked>) {
    %a = ttg.local_alloc : () -> !ttg.memdesc<4xi32, #shared, #smem, mutable>
    %t0 = ttg.async_copy_global_to_local %ptrs, %a : tensor<4x!tt.ptr<i32>, #blocked> -> <4xi32, #shared, #smem, mutable>
    %t1 = ttg.async_commit_group
    ttg.local_dealloc %a : !ttg.memdesc<4xi32, #shared, #smem, mutable>
    %t2 = ttg.async_wait %t1 {num = 0 : i32}
    tt.return
  }
}
