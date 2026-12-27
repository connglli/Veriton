// Verify pendingAsyncGroups_ are preserved across asymmetric scf.if branches
// when one branch commits an async copy group and the other does not.
// RUN: bash -c 'out=$(%veriton-tv %s); rc=$?; test "$rc" -eq 1 && echo "$out" | grep -q "Transformation doesn'\''t verify!"'
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-warps" = 1 : i32} {
  tt.func @src(%p: !tt.ptr<i32>, %cond: i1) -> tensor<4xi32, #blocked> {
    %c0 = arith.constant dense<0> : tensor<4xi32, #blocked>
    %buf = ttg.local_alloc %c0 : (tensor<4xi32, #blocked>) -> !ttg.memdesc<4xi32, #shared, #smem, mutable>
    %ptrs = tt.splat %p : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>, #blocked>
    scf.if %cond {
      %tok = ttg.async_copy_global_to_local %ptrs, %buf : tensor<4x!tt.ptr<i32>, #blocked> -> <4xi32, #shared, #smem, mutable>
      %cg = ttg.async_commit_group
      scf.yield
    }
    %w = ttg.async_wait {num = 0 : i32}
    %res = ttg.local_load %buf : !ttg.memdesc<4xi32, #shared, #smem, mutable> -> tensor<4xi32, #blocked>
    tt.return %res : tensor<4xi32, #blocked>
  }
  tt.func @tgt(%p: !tt.ptr<i32>, %cond: i1) -> tensor<4xi32, #blocked> {
    %c0 = arith.constant dense<0> : tensor<4xi32, #blocked>
    tt.return %c0 : tensor<4xi32, #blocked>
  }
}
