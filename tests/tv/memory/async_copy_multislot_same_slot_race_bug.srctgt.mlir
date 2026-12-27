// Multi-slot SMEM ring buffer: reading slot 1 after async_wait {num = 1} while
// slot 1's async copy is still in flight MUST be caught as a data race (UB).
// RUN: bash -c '%veriton-tv %s | grep -q "Transformation doesn'\''t verify!"'
// RUN: bash -c '%veriton-eval --arg=0=0x10000 %s | grep -q "CONFIRMED_UB"'
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  tt.func public @src(%p: !tt.ptr<i32>) -> tensor<4xi32, #blocked> {
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32, #blocked>
    %bp = tt.splat %p : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>, #blocked>
    %ptrs = tt.addptr %bp, %r : tensor<4x!tt.ptr<i32>, #blocked>, tensor<4xi32, #blocked>
    %v = tt.load %ptrs : tensor<4x!tt.ptr<i32>, #blocked>
    tt.return %v : tensor<4xi32, #blocked>
  }
  tt.func public @tgt(%p: !tt.ptr<i32>) -> tensor<4xi32, #blocked> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32, #blocked>
    %bp = tt.splat %p : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>, #blocked>
    %ptrs = tt.addptr %bp, %r : tensor<4x!tt.ptr<i32>, #blocked>, tensor<4xi32, #blocked>
    %buf = ttg.local_alloc : () -> !ttg.memdesc<2x4xi32, #shared, #smem, mutable>
    %s0 = ttg.memdesc_index %buf[%c0] : !ttg.memdesc<2x4xi32, #shared, #smem, mutable> -> !ttg.memdesc<4xi32, #shared, #smem, mutable>
    %t0 = ttg.async_copy_global_to_local %ptrs, %s0 : tensor<4x!tt.ptr<i32>, #blocked> -> <4xi32, #shared, #smem, mutable>
    %g0 = ttg.async_commit_group tokens %t0
    %s1 = ttg.memdesc_index %buf[%c1] : !ttg.memdesc<2x4xi32, #shared, #smem, mutable> -> !ttg.memdesc<4xi32, #shared, #smem, mutable>
    %t1 = ttg.async_copy_global_to_local %ptrs, %s1 : tensor<4x!tt.ptr<i32>, #blocked> -> <4xi32, #shared, #smem, mutable>
    %g1 = ttg.async_commit_group tokens %t1
    %w1 = ttg.async_wait %g0 {num = 1 : i32}
    %v = ttg.local_load %s1 token %w1 : !ttg.memdesc<4xi32, #shared, #smem, mutable> -> tensor<4xi32, #blocked>
    %w0 = ttg.async_wait {num = 0 : i32}
    ttg.local_dealloc %buf : !ttg.memdesc<2x4xi32, #shared, #smem, mutable>
    tt.return %v : tensor<4xi32, #blocked>
  }
}
