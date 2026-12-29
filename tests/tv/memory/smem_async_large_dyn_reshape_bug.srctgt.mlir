// Verify exact async-copy hazard tracking across memdesc_reshape with dynamic
// views exceeding 256 index pairs (16 * 32 = 512): disjoint flat ranges must
// NOT over-approximate UB and make refinement vacuous.
// RUN: bash -c 'out=$(%veriton-tv %s); rc=$?; test "$rc" -eq 1 && echo "$out" | grep -q "Transformation doesn'\''t verify!"'
// RUN: %veriton-eval --eval --func=src --arg=0=0x10000 --arg=1=0 %s | grep -q "Outcome: OK"
// RUN: %veriton-eval --eval --func=src --arg=0=0x10000 --arg=1=1 %s | grep -q "Outcome: OK"
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 1], order = [1, 0]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 32}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @src(%p: !tt.ptr<i32>, %cond: i1) -> i32 {
    %buf = ttg.local_alloc : () -> !ttg.memdesc<4x16xi32, #shared, #smem, mutable>
    %sub = scf.if %cond -> (!ttg.memdesc<1x16xi32, #shared, #smem, mutable, 4x16>) {
      %s0 = ttg.memdesc_subslice %buf[0, 0] : !ttg.memdesc<4x16xi32, #shared, #smem, mutable> -> !ttg.memdesc<1x16xi32, #shared, #smem, mutable, 4x16>
      scf.yield %s0 : !ttg.memdesc<1x16xi32, #shared, #smem, mutable, 4x16>
    } else {
      %s1 = ttg.memdesc_subslice %buf[1, 0] : !ttg.memdesc<4x16xi32, #shared, #smem, mutable> -> !ttg.memdesc<1x16xi32, #shared, #smem, mutable, 4x16>
      scf.yield %s1 : !ttg.memdesc<1x16xi32, #shared, #smem, mutable, 4x16>
    }
    %pt = tt.splat %p : !tt.ptr<i32> -> tensor<1x16x!tt.ptr<i32>, #blocked>
    %tok = ttg.async_copy_global_to_local %pt, %sub : tensor<1x16x!tt.ptr<i32>, #blocked> -> !ttg.memdesc<1x16xi32, #shared, #smem, mutable, 4x16>
    %c = ttg.async_commit_group
    %rsh = ttg.memdesc_reshape %buf : !ttg.memdesc<4x16xi32, #shared, #smem, mutable> -> !ttg.memdesc<2x32xi32, #shared, #smem, mutable>
    %disjoint = ttg.memdesc_subslice %rsh[1, 0] : !ttg.memdesc<2x32xi32, #shared, #smem, mutable> -> !ttg.memdesc<1x32xi32, #shared, #smem, mutable, 2x32>
    %v = ttg.local_load %disjoint : !ttg.memdesc<1x32xi32, #shared, #smem, mutable, 2x32> -> tensor<1x32xi32, #blocked>
    %w = ttg.async_wait %c {num = 0 : i32}
    ttg.local_dealloc %buf : !ttg.memdesc<4x16xi32, #shared, #smem, mutable>
    %zero = arith.constant 0 : i32
    tt.return %zero : i32
  }

  tt.func public @tgt(%p: !tt.ptr<i32>, %cond: i1) -> i32 {
    %one = arith.constant 1 : i32
    tt.return %one : i32
  }
}
