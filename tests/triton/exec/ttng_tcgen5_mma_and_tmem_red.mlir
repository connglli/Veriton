// Upstream Triton executable test: test/TritonNvidiaGPU/ (tc_gen5_mma + tmem_load redOp)
// Verifies Blackwell TMEM alloc, tc_gen5_mma (useD=false then useD=true), and tmem_load max reduction.
// RUN: %veriton-eval --eval %s | grep -qF "ret_0 = [48 (0x42400000), 48 (0x42400000), 48 (0x42400000), 48 (0x42400000)"
// RUN: %veriton-exec %s | grep -q "Status: UB-free"
#blocked = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1d = #ttg.slice<{dim = 1, parent = #blocked}>
#shared_a = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = false, elementBitWidth = 16}>
#shared_b = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = true, elementBitWidth = 16}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 16, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @tmem_mma_red() -> tensor<128xf32, #blocked1d> {
    %true = arith.constant true
    %false = arith.constant false
    %ca = arith.constant dense<2.0> : tensor<128x16xf16, #blocked>
    %cb = arith.constant dense<1.0> : tensor<16x16xf16, #blocked>
    %c0 = arith.constant dense<99.0> : tensor<128x16xf32, #blocked>
    %sa = ttg.local_alloc %ca : (tensor<128x16xf16, #blocked>) -> !ttg.memdesc<128x16xf16, #shared_a, #smem>
    %sb = ttg.local_alloc %cb : (tensor<16x16xf16, #blocked>) -> !ttg.memdesc<16x16xf16, #shared_b, #smem>
    %d = ttng.tmem_alloc %c0 : (tensor<128x16xf32, #blocked>) -> !ttg.memdesc<128x16xf32, #tmem, #ttng.tensor_memory, mutable>
    ttng.tc_gen5_mma %sa, %sb, %d, %false, %true : !ttg.memdesc<128x16xf16, #shared_a, #smem>, !ttg.memdesc<16x16xf16, #shared_b, #smem>, !ttg.memdesc<128x16xf32, #tmem, #ttng.tensor_memory, mutable>
    %cb2 = arith.constant dense<0.5> : tensor<16x16xf16, #blocked>
    %sb2 = ttg.local_alloc %cb2 : (tensor<16x16xf16, #blocked>) -> !ttg.memdesc<16x16xf16, #shared_b, #smem>
    ttng.tc_gen5_mma %sa, %sb2, %d, %true, %true : !ttg.memdesc<128x16xf16, #shared_a, #smem>, !ttg.memdesc<16x16xf16, #shared_b, #smem>, !ttg.memdesc<128x16xf32, #tmem, #ttng.tensor_memory, mutable>
    %res, %red = ttng.tmem_load %d {redOp = #ttng.redOp<max>} : !ttg.memdesc<128x16xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x16xf32, #blocked>, tensor<128xf32, #blocked1d>
    tt.return %red : tensor<128xf32, #blocked1d>
  }
}
