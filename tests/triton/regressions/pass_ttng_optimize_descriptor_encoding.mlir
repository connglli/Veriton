// Upstream Triton compiler pass test: test/TritonNvidiaGPU/optimize_descriptor_encoding.mlir (chunk 1)
// Verifies --passes=triton-nvidia-optimize-descriptor-encoding preserves semantics (1 functions verified).
// PASSES: triton-nvidia-optimize-descriptor-encoding
// TEST-ARGS: --unroll=4
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#padded = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = false, elementBitWidth = 8, fp4Padded = true}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100"} {
  tt.func @fp4_padded_small_k32(%desc: !tt.tensordesc<128x16xi8>) {
    %c0 = arith.constant 0 : i32
    %v = tt.descriptor_load %desc[%c0, %c0] : !tt.tensordesc<128x16xi8> -> tensor<128x16xi8, #blocked>
    %s = ttg.local_alloc %v : (tensor<128x16xi8, #blocked>) -> !ttg.memdesc<128x16xi8, #padded, #smem>
    tt.return
  }
}
