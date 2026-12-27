// Verify tc_gen5_mma poison useD propagates poison into TMEM outputs (matching
// PTX enable-input-d data operand semantics) rather than triggering immediate UB,
// so optimizing select(cond, 0, acc) into useD=!cond verifies when TMEM output is unused.
// RUN: %veriton-tv --unroll=4 --passes="tritongpu-optimize-accumulator-init" %s | grep -q "Transformation seems to be correct!"
// RUN: %veriton-tv --unroll=4 --concrete-precheck --passes="tritongpu-optimize-accumulator-init" %s | grep -q "Transformation seems to be correct!"
// RUN: bash -c '%veriton-eval --eval --arg=0=2147483647 %s | grep -q "Outcome: OK"'
#blocked = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = false, elementBitWidth = 16}>
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 16, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @test_opt_acc_init_poison_used(%x: i32) -> i32 {
    %true = arith.constant true
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %p = arith.addi %x, %c1 overflow<nsw> : i32
    %cond = arith.cmpi eq, %p, %c0 : i32
    %a_val = arith.constant dense<1.0> : tensor<128x16xf16, #blocked>
    %b_val = arith.constant dense<1.0> : tensor<16x16xf16, #blocked>
    %a_sm = ttg.local_alloc %a_val : (tensor<128x16xf16, #blocked>) -> !ttg.memdesc<128x16xf16, #shared, #ttg.shared_memory>
    %b_sm = ttg.local_alloc %b_val : (tensor<16x16xf16, #blocked>) -> !ttg.memdesc<16x16xf16, #shared, #ttg.shared_memory>
    %zero = arith.constant dense<0.0> : tensor<128x16xf32, #blocked>
    %init = arith.constant dense<1.0> : tensor<128x16xf32, #blocked>
    %res = scf.for %i = %c0 to %c1 step %c1 iter_args(%acc = %init) -> (tensor<128x16xf32, #blocked>) : i32 {
      %v = arith.select %cond, %zero, %acc : tensor<128x16xf32, #blocked>
      %tmem, %tok0 = ttng.tmem_alloc %v : (tensor<128x16xf32, #blocked>) -> (!ttg.memdesc<128x16xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.async.token)
      %tok1 = ttng.tc_gen5_mma %a_sm, %b_sm, %tmem[%tok0], %true, %true : !ttg.memdesc<128x16xf16, #shared, #ttg.shared_memory>, !ttg.memdesc<16x16xf16, #shared, #ttg.shared_memory>, !ttg.memdesc<128x16xf32, #tmem, #ttng.tensor_memory, mutable>
      %out, %tok2 = ttng.tmem_load %tmem[%tok1] : !ttg.memdesc<128x16xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x16xf32, #blocked>
      scf.yield %out : tensor<128x16xf32, #blocked>
    }
    tt.return %c0 : i32
  }
}
