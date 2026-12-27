// Verify dynamic out-of-bounds memdesc_index in Eval/ConcretePrecheck returns
// poison cleanly without heap buffer overflow.
// RUN: %veriton-eval --eval --arg=0=999999 --arg=1=7 %s | grep -q "Return poison: yes"
// RUN: %veriton-tv --concrete-precheck %s | grep -q "Transformation seems to be correct!"
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 1], warpsPerCTA = [1, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 1 : i32} {
  tt.func @src(%idx: i32, %v: i32) -> tensor<4x4xi32, #blocked> {
    %buf = ttg.local_alloc : () -> !ttg.memdesc<4x4x4xi32, #shared, #smem, mutable>
    %s = ttg.memdesc_index %buf[%idx] : !ttg.memdesc<4x4x4xi32, #shared, #smem, mutable> -> !ttg.memdesc<4x4xi32, #shared, #smem, mutable>
    %tile = tt.splat %v : i32 -> tensor<4x4xi32, #blocked>
    ttg.local_store %tile, %s : tensor<4x4xi32, #blocked> -> !ttg.memdesc<4x4xi32, #shared, #smem, mutable>
    %r = ttg.local_load %s : !ttg.memdesc<4x4xi32, #shared, #smem, mutable> -> tensor<4x4xi32, #blocked>
    ttg.local_dealloc %buf : !ttg.memdesc<4x4x4xi32, #shared, #smem, mutable>
    tt.return %r : tensor<4x4xi32, #blocked>
  }

  tt.func @tgt(%idx: i32, %v: i32) -> tensor<4x4xi32, #blocked> {
    %buf = ttg.local_alloc : () -> !ttg.memdesc<4x4x4xi32, #shared, #smem, mutable>
    %s = ttg.memdesc_index %buf[%idx] : !ttg.memdesc<4x4x4xi32, #shared, #smem, mutable> -> !ttg.memdesc<4x4xi32, #shared, #smem, mutable>
    %tile = tt.splat %v : i32 -> tensor<4x4xi32, #blocked>
    ttg.local_store %tile, %s : tensor<4x4xi32, #blocked> -> !ttg.memdesc<4x4xi32, #shared, #smem, mutable>
    %r = ttg.local_load %s : !ttg.memdesc<4x4xi32, #shared, #smem, mutable> -> tensor<4x4xi32, #blocked>
    ttg.local_dealloc %buf : !ttg.memdesc<4x4x4xi32, #shared, #smem, mutable>
    tt.return %r : tensor<4x4xi32, #blocked>
  }
}
