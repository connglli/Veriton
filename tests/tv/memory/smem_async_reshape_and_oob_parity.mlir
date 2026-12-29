// Verifies SMEM async-copy hazard precision across memdesc_reshape disjoint
// subslices and out-of-bounds static/dynamic memdesc_index views (SMT/Eval parity).
// RUN: bash -c 'out=$(%veriton-tv %s); rc=$?; test "$rc" -eq 1 && echo "$out" | grep -q "Transformation doesn'\''t verify!"'
// RUN: %veriton-eval --eval --func=src --arg=0=0x10000 %s | grep -q "Outcome: OK"
// RUN: %veriton-exec --func=oob_static_async %s | grep -q "Sample defined execution:"
// RUN: %veriton-eval --eval --func=oob_static_async --arg=0=0x10000 %s | grep -q "Outcome: OK"
// RUN: %veriton-exec --func=oob_dyn_async %s | grep -q "Sample defined execution:"
// RUN: %veriton-eval --eval --func=oob_dyn_async --arg=0=0x10000 --arg=1=5 %s | grep -q "Outcome: OK"
// RUN: not %veriton-exec --func=inbounds_dyn_async %s | grep -q "Status: Always UB"
// RUN: not %veriton-eval --eval --func=inbounds_dyn_async --arg=0=0x10000 --arg=1=1 %s | grep -q "Outcome: UB"
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
#blocked2x2 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [16, 2], warpsPerCTA = [1, 1], order = [1, 0]}>
#blocked1x4 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [8, 4], warpsPerCTA = [1, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#nvmma = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 32}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @src(%p: !tt.ptr<i32>) -> i32 {
    %c0 = arith.constant 0 : i32
    %bp = tt.splat %p : !tt.ptr<i32> -> tensor<2x2x!tt.ptr<i32>, #blocked2x2>
    %buf = ttg.local_alloc : () -> !ttg.memdesc<4x2xi32, #nvmma, #smem, mutable>
    %lo = ttg.memdesc_subslice %buf[0, 0] : !ttg.memdesc<4x2xi32, #nvmma, #smem, mutable> -> !ttg.memdesc<2x2xi32, #nvmma, #smem, mutable, 4x2>
    %t0 = ttg.async_copy_global_to_local %bp, %lo : tensor<2x2x!tt.ptr<i32>, #blocked2x2> -> <2x2xi32, #nvmma, #smem, mutable, 4x2>
    %g0 = ttg.async_commit_group tokens %t0
    %rsh = ttg.memdesc_reshape %buf : !ttg.memdesc<4x2xi32, #nvmma, #smem, mutable> -> !ttg.memdesc<2x4xi32, #nvmma, #smem, mutable>
    %hi = ttg.memdesc_subslice %rsh[1, 0] : !ttg.memdesc<2x4xi32, #nvmma, #smem, mutable> -> !ttg.memdesc<1x4xi32, #nvmma, #smem, mutable, 2x4>
    %ld = ttg.local_load %hi : !ttg.memdesc<1x4xi32, #nvmma, #smem, mutable, 2x4> -> tensor<1x4xi32, #blocked1x4>
    %w = ttg.async_wait %g0 {num = 0 : i32}
    ttg.local_dealloc %buf : !ttg.memdesc<4x2xi32, #nvmma, #smem, mutable>
    tt.return %c0 : i32
  }

  tt.func public @tgt(%p: !tt.ptr<i32>) -> i32 {
    %c1 = arith.constant 1 : i32
    %bp = tt.splat %p : !tt.ptr<i32> -> tensor<2x2x!tt.ptr<i32>, #blocked2x2>
    %buf = ttg.local_alloc : () -> !ttg.memdesc<4x2xi32, #nvmma, #smem, mutable>
    %lo = ttg.memdesc_subslice %buf[0, 0] : !ttg.memdesc<4x2xi32, #nvmma, #smem, mutable> -> !ttg.memdesc<2x2xi32, #nvmma, #smem, mutable, 4x2>
    %t0 = ttg.async_copy_global_to_local %bp, %lo : tensor<2x2x!tt.ptr<i32>, #blocked2x2> -> <2x2xi32, #nvmma, #smem, mutable, 4x2>
    %g0 = ttg.async_commit_group tokens %t0
    %w = ttg.async_wait %g0 {num = 0 : i32}
    ttg.local_dealloc %buf : !ttg.memdesc<4x2xi32, #nvmma, #smem, mutable>
    tt.return %c1 : i32
  }

  tt.func public @oob_static_async(%p: !tt.ptr<i32>) -> i32 {
    %c0 = arith.constant 0 : i32
    %c5 = arith.constant 5 : i32
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32, #blocked>
    %bp = tt.splat %p : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>, #blocked>
    %ptrs = tt.addptr %bp, %r : tensor<4x!tt.ptr<i32>, #blocked>, tensor<4xi32, #blocked>
    %buf = ttg.local_alloc : () -> !ttg.memdesc<2x4xi32, #shared, #smem, mutable>
    %oob = ttg.memdesc_index %buf[%c5] : !ttg.memdesc<2x4xi32, #shared, #smem, mutable> -> !ttg.memdesc<4xi32, #shared, #smem, mutable>
    %t0 = ttg.async_copy_global_to_local %ptrs, %oob : tensor<4x!tt.ptr<i32>, #blocked> -> <4xi32, #shared, #smem, mutable>
    %ld = ttg.local_load %oob : !ttg.memdesc<4xi32, #shared, #smem, mutable> -> tensor<4xi32, #blocked>
    tt.return %c0 : i32
  }

  tt.func public @oob_dyn_async(%p: !tt.ptr<i32>, %x: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %c2 = arith.constant 2 : i32
    %idx = arith.maxui %x, %c2 : i32
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32, #blocked>
    %bp = tt.splat %p : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>, #blocked>
    %ptrs = tt.addptr %bp, %r : tensor<4x!tt.ptr<i32>, #blocked>, tensor<4xi32, #blocked>
    %buf = ttg.local_alloc : () -> !ttg.memdesc<2x4xi32, #shared, #smem, mutable>
    %oob = ttg.memdesc_index %buf[%idx] : !ttg.memdesc<2x4xi32, #shared, #smem, mutable> -> !ttg.memdesc<4xi32, #shared, #smem, mutable>
    %t0 = ttg.async_copy_global_to_local %ptrs, %oob : tensor<4x!tt.ptr<i32>, #blocked> -> <4xi32, #shared, #smem, mutable>
    %ld = ttg.local_load %oob : !ttg.memdesc<4xi32, #shared, #smem, mutable> -> tensor<4xi32, #blocked>
    tt.return %c0 : i32
  }

  tt.func public @inbounds_dyn_async(%p: !tt.ptr<i32>, %x: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %idx = arith.minui %x, %c1 : i32
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32, #blocked>
    %bp = tt.splat %p : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>, #blocked>
    %ptrs = tt.addptr %bp, %r : tensor<4x!tt.ptr<i32>, #blocked>, tensor<4xi32, #blocked>
    %buf = ttg.local_alloc : () -> !ttg.memdesc<2x4xi32, #shared, #smem, mutable>
    %inb = ttg.memdesc_index %buf[%idx] : !ttg.memdesc<2x4xi32, #shared, #smem, mutable> -> !ttg.memdesc<4xi32, #shared, #smem, mutable>
    %t0 = ttg.async_copy_global_to_local %ptrs, %inb : tensor<4x!tt.ptr<i32>, #blocked> -> <4xi32, #shared, #smem, mutable>
    %ld = ttg.local_load %inb : !ttg.memdesc<4xi32, #shared, #smem, mutable> -> tensor<4xi32, #blocked>
    tt.return %c0 : i32
  }
}
