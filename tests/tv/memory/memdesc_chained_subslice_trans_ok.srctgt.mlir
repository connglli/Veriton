// Verify chained memdesc_subslice and memdesc_trans compose accurately in both
// SMT and Eval: subslice([2, 0]) -> trans([1, 0]) -> subslice([2, 0]) -> trans([1, 0])
// equals a single subslice([2, 2]) on the 4x4 buffer.
// RUN: %veriton-tv %s | grep -q "Transformation seems to be correct!"
// RUN: %veriton-eval --arg=0="[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16]" %s | grep -q "DISAGREE_EQUAL"
#blocked4 = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [1, 1], warpsPerCTA = [1, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [2, 2], threadsPerWarp = [1, 1], warpsPerCTA = [1, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#sharedT = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0, 1]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 1 : i32} {
  tt.func public @src(%x: tensor<4x4xi32, #blocked4>) -> tensor<2x2xi32, #blocked2> {
    %a = ttg.local_alloc %x : (tensor<4x4xi32, #blocked4>) -> !ttg.memdesc<4x4xi32, #shared, #smem, mutable>
    %s1 = ttg.memdesc_subslice %a[2, 0] : !ttg.memdesc<4x4xi32, #shared, #smem, mutable> -> !ttg.memdesc<2x4xi32, #shared, #smem, mutable, 4x4>
    %t1 = ttg.memdesc_trans %s1 {order = array<i32: 1, 0>} : !ttg.memdesc<2x4xi32, #shared, #smem, mutable, 4x4> -> !ttg.memdesc<4x2xi32, #sharedT, #smem, mutable, 4x4>
    %s2 = ttg.memdesc_subslice %t1[2, 0] : !ttg.memdesc<4x2xi32, #sharedT, #smem, mutable, 4x4> -> !ttg.memdesc<2x2xi32, #sharedT, #smem, mutable, 4x4>
    %t2 = ttg.memdesc_trans %s2 {order = array<i32: 1, 0>} : !ttg.memdesc<2x2xi32, #sharedT, #smem, mutable, 4x4> -> !ttg.memdesc<2x2xi32, #shared, #smem, mutable, 4x4>
    %v = ttg.local_load %t2 : !ttg.memdesc<2x2xi32, #shared, #smem, mutable, 4x4> -> tensor<2x2xi32, #blocked2>
    tt.return %v : tensor<2x2xi32, #blocked2>
  }

  tt.func public @tgt(%x: tensor<4x4xi32, #blocked4>) -> tensor<2x2xi32, #blocked2> {
    %a = ttg.local_alloc %x : (tensor<4x4xi32, #blocked4>) -> !ttg.memdesc<4x4xi32, #shared, #smem, mutable>
    %s = ttg.memdesc_subslice %a[2, 2] : !ttg.memdesc<4x4xi32, #shared, #smem, mutable> -> !ttg.memdesc<2x2xi32, #shared, #smem, mutable, 4x4>
    %v = ttg.local_load %s : !ttg.memdesc<2x2xi32, #shared, #smem, mutable, 4x4> -> tensor<2x2xi32, #blocked2>
    tt.return %v : tensor<2x2xi32, #blocked2>
  }
}
