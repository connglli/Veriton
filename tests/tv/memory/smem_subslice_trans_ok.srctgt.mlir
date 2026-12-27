// Sound: memdesc_trans + local_load equals tt.trans.
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [2, 2], warpsPerCTA = [1, 1], order = [1, 0]}>
#blockedT = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [2, 2], warpsPerCTA = [1, 1], order = [0, 1]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#sharedT = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0, 1]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 4 : i32} {
  tt.func public @src(%x: tensor<2x2xi32, #blocked>) -> tensor<2x2xi32, #blockedT> {
    %a = ttg.local_alloc %x : (tensor<2x2xi32, #blocked>) -> !ttg.memdesc<2x2xi32, #shared, #smem, mutable>
    %t = ttg.memdesc_trans %a {order = array<i32: 1, 0>} : !ttg.memdesc<2x2xi32, #shared, #smem, mutable> -> !ttg.memdesc<2x2xi32, #sharedT, #smem, mutable>
    %v = ttg.local_load %t : !ttg.memdesc<2x2xi32, #sharedT, #smem, mutable> -> tensor<2x2xi32, #blockedT>
    tt.return %v : tensor<2x2xi32, #blockedT>
  }
  tt.func public @tgt(%x: tensor<2x2xi32, #blocked>) -> tensor<2x2xi32, #blockedT> {
    %t = tt.trans %x {order = array<i32: 1, 0>} : tensor<2x2xi32, #blocked> -> tensor<2x2xi32, #blockedT>
    tt.return %t : tensor<2x2xi32, #blockedT>
  }
}
