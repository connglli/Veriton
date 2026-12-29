// Verifies AtomicCAS unconditional write-permission UB, WAW async_copy UB,
// TCGen5MMA SMEM async-copy hazard UB, and FP8 dot maxNumImpreciseAcc UNKNOWN.
// RUN: not %veriton-tv %s | grep -q "Source is more defined than target"
// RUN: not %veriton-exec --func=async_waw_ub %s | grep -q "Status: Always UB"
// RUN: not %veriton-eval --eval --func=async_waw_ub --arg=0=0x10000 %s | grep -q "Outcome: UB"
// RUN: not %veriton-exec --func=tcgen5_unwaited_smem_ub %s | grep -q "Status: Always UB"
// RUN: not %veriton-tv --passes=canonicalize --func=fp8_dot_imprecise %s | grep -q "dot_imprecise_acc"
#blocked1 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = false, elementBitWidth = 16}>
#shared_b = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = true, elementBitWidth = 16}>
#shared32 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 16, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  // @src only reads %p; @tgt executes atomic_cas whose compare always fails.
  // AtomicCAS still requires write permission on %p.
  tt.func public @src(%p: !tt.ptr<i32>) -> i32 {
    %v = tt.load %p : !tt.ptr<i32>
    tt.return %v : i32
  }

  tt.func public @tgt(%p: !tt.ptr<i32>) -> i32 {
    %v = tt.load %p : !tt.ptr<i32>
    %c1 = arith.constant 1 : i32
    %neq = arith.addi %v, %c1 : i32
    %old = tt.atomic_cas relaxed, gpu, %p, %neq, %c1 : (!tt.ptr<i32>, i32, i32) -> i32
    tt.return %old : i32
  }

  tt.func public @async_waw_ub(%p: !tt.ptr<i32>) {
    %off = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32, #blocked1>
    %pb = tt.splat %p : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>, #blocked1>
    %ptrs = tt.addptr %pb, %off : tensor<4x!tt.ptr<i32>, #blocked1>, tensor<4xi32, #blocked1>
    %buf = ttg.local_alloc : () -> !ttg.memdesc<4xi32, #shared32, #smem, mutable>
    %t0 = ttg.async_copy_global_to_local %ptrs, %buf : tensor<4x!tt.ptr<i32>, #blocked1> -> <4xi32, #shared32, #smem, mutable>
    %t1 = ttg.async_copy_global_to_local %ptrs, %buf : tensor<4x!tt.ptr<i32>, #blocked1> -> <4xi32, #shared32, #smem, mutable>
    tt.return
  }

  tt.func public @tcgen5_unwaited_smem_ub(%p: !tt.ptr<f16>) {
    %true = arith.constant true
    %false = arith.constant false
    %pa = tt.splat %p : !tt.ptr<f16> -> tensor<128x16x!tt.ptr<f16>, #blocked2>
    %cb = arith.constant dense<1.0> : tensor<16x16xf16, #blocked2>
    %c0 = arith.constant dense<0.0> : tensor<128x16xf32, #blocked2>
    %sa = ttg.local_alloc : () -> !ttg.memdesc<128x16xf16, #shared, #smem, mutable>
    %sb = ttg.local_alloc %cb : (tensor<16x16xf16, #blocked2>) -> !ttg.memdesc<16x16xf16, #shared_b, #smem>
    %d = ttng.tmem_alloc %c0 : (tensor<128x16xf32, #blocked2>) -> !ttg.memdesc<128x16xf32, #tmem, #ttng.tensor_memory, mutable>
    %t0 = ttg.async_copy_global_to_local %pa, %sa : tensor<128x16x!tt.ptr<f16>, #blocked2> -> <128x16xf16, #shared, #smem, mutable>
    ttng.tc_gen5_mma %sa, %sb, %d, %false, %true : !ttg.memdesc<128x16xf16, #shared, #smem, mutable>, !ttg.memdesc<16x16xf16, #shared_b, #smem>, !ttg.memdesc<128x16xf32, #tmem, #ttng.tensor_memory, mutable>
    tt.return
  }

  tt.func public @fp8_dot_imprecise(%a: tensor<2x2xf8E4M3FN>, %b: tensor<2x2xf8E4M3FN>) -> tensor<2x2xf32> {
    %z = arith.constant dense<0.0> : tensor<2x2xf32>
    %c = tt.dot %a, %b, %z {maxNumImpreciseAcc = 1 : i32} : tensor<2x2xf8E4M3FN> * tensor<2x2xf8E4M3FN> -> tensor<2x2xf32>
    tt.return %c : tensor<2x2xf32>
  }
}
