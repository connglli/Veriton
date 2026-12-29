// Upstream Triton executable test: test/TritonGPU/ (local_alloc, memdesc_trans, async_copy, async_wait)
// Verifies SMEM async copy, commit, wait, transpose, and dealloc via veriton-eval & veriton-exec.
// RUN: %veriton-eval --eval --arg=0=0x10000 --mem=0x10000=01000000020000000300000004000000 %s | grep -q "ret_0 = \[0x1, 0x3, 0x2, 0x4\]"
// RUN: %veriton-exec %s | grep -q "Sample defined execution"
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [4, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#shared_t = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0, 1]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @smem_async_trans(%base: !tt.ptr<i32>) -> tensor<2x2xi32, #blocked> {
    %offs = arith.constant dense<[[0, 1], [2, 3]]> : tensor<2x2xi32, #blocked>
    %bp = tt.splat %base : !tt.ptr<i32> -> tensor<2x2x!tt.ptr<i32>, #blocked>
    %ptrs = tt.addptr %bp, %offs : tensor<2x2x!tt.ptr<i32>, #blocked>, tensor<2x2xi32, #blocked>
    %buf = ttg.local_alloc : () -> !ttg.memdesc<2x2xi32, #shared, #smem, mutable>
    %tok = ttg.async_copy_global_to_local %ptrs, %buf : tensor<2x2x!tt.ptr<i32>, #blocked> -> <2x2xi32, #shared, #smem, mutable>
    %grp = ttg.async_commit_group tokens %tok
    %w = ttg.async_wait %grp {num = 0 : i32}
    %tr = ttg.memdesc_trans %buf {order = array<i32: 1, 0>} : !ttg.memdesc<2x2xi32, #shared, #smem, mutable> -> !ttg.memdesc<2x2xi32, #shared_t, #smem, mutable>
    %r = ttg.local_load %tr : !ttg.memdesc<2x2xi32, #shared_t, #smem, mutable> -> tensor<2x2xi32, #blocked>
    ttg.local_dealloc %buf : !ttg.memdesc<2x2xi32, #shared, #smem, mutable>
    tt.return %r : tensor<2x2xi32, #blocked>
  }
}
