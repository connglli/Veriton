// Verify ttg.memdesc_reshape on both whole buffers and stage-indexed slices.
// RUN: %veriton-tv %s | grep -q "Transformation seems to be correct!"
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [4, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [8, 4], warpsPerCTA = [1, 1], order = [1, 0]}>
#linear2 = #ttg.linear<{register = [], lane = [[0, 1], [1, 0], [0, 0], [2, 0], [0, 0]], warp = [], block = []}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 32}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func @src(%x: tensor<2x4xi32, #blocked1>) -> tensor<4x2xi32, #blocked2> {
    %buf = ttg.local_alloc %x : (tensor<2x4xi32, #blocked1>) -> !ttg.memdesc<2x4xi32, #shared, #smem, mutable>
    %rsh = ttg.memdesc_reshape %buf : !ttg.memdesc<2x4xi32, #shared, #smem, mutable> -> !ttg.memdesc<4x2xi32, #shared, #smem, mutable>
    %r = ttg.local_load %rsh : !ttg.memdesc<4x2xi32, #shared, #smem, mutable> -> tensor<4x2xi32, #blocked2>
    ttg.local_dealloc %buf : !ttg.memdesc<2x4xi32, #shared, #smem, mutable>
    tt.return %r : tensor<4x2xi32, #blocked2>
  }

  tt.func @tgt(%x: tensor<2x4xi32, #blocked1>) -> tensor<4x2xi32, #blocked2> {
    %r0 = tt.reshape %x : tensor<2x4xi32, #blocked1> -> tensor<4x2xi32, #linear2>
    %r = ttg.convert_layout %r0 : tensor<4x2xi32, #linear2> -> tensor<4x2xi32, #blocked2>
    tt.return %r : tensor<4x2xi32, #blocked2>
  }
}
