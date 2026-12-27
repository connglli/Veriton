// Verify ttng.tmem_load integer MAX reduction and ttng.tc_gen5_mma with i8
// memdesc storage + explicit FP8 a_type/b_type work in both SMT and Eval.
// RUN: %veriton-tv %s | grep -q "Transformation seems to be correct!"
// RUN: %veriton-eval %s | grep -q "DISAGREE_EQUAL"
#blocked = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked32 = #ttg.blocked<{sizePerThread = [1, 32], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#slice0 = #ttg.slice<{dim = 0, parent = #blocked}>
#slice1 = #ttg.slice<{dim = 1, parent = #blocked}>
#tmem2 = #ttng.tensor_memory_encoding<blockM = 128, blockN = 2, colStride = 1>
#tmem32 = #ttng.tensor_memory_encoding<blockM = 128, blockN = 32, colStride = 1>
#shared8 = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = false, elementBitWidth = 8}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @src() -> (tensor<128xi32, #slice1>, tensor<128x32xf32, #blocked32>) {
    %cneg = arith.constant dense<-5> : tensor<128x2xi32, #blocked>
    %cpos = arith.constant dense<7> : tensor<128x2xi32, #blocked>
    %r = tt.make_range {start = 0 : i32, end = 2 : i32} : tensor<2xi32, #slice0>
    %re = tt.expand_dims %r {axis = 0 : i32} : tensor<2xi32, #slice0> -> tensor<1x2xi32, #blocked>
    %rb = tt.broadcast %re : tensor<1x2xi32, #blocked> -> tensor<128x2xi32, #blocked>
    %z = arith.constant dense<0> : tensor<128x2xi32, #blocked>
    %sel = arith.cmpi eq, %rb, %z : tensor<128x2xi32, #blocked>
    %m2 = arith.select %sel, %cneg, %cpos : tensor<128x2xi1, #blocked>, tensor<128x2xi32, #blocked>
    %tm = ttng.tmem_alloc %m2 : (tensor<128x2xi32, #blocked>) -> !ttg.memdesc<128x2xi32, #tmem2, #ttng.tensor_memory, mutable>
    %ld, %red = ttng.tmem_load %tm {redOp = #ttng.redOp<max>} : !ttg.memdesc<128x2xi32, #tmem2, #ttng.tensor_memory, mutable> -> tensor<128x2xi32, #blocked>, tensor<128xi32, #slice1>

    // 0x38 in f8E4M3FN (a_type=0) is 1.0; 0x38 in f8E5M2 (b_type=1) is 0.5;
    // dot of 128x32 (1.0) * 32x32 (0.5) = 16.0.
    %false = arith.constant false
    %true = arith.constant true
    %c0 = arith.constant dense<0.0> : tensor<128x32xf32, #blocked32>
    %ca = arith.constant dense<56> : tensor<128x32xi8, #blocked32>
    %cb = arith.constant dense<56> : tensor<32x32xi8, #blocked32>
    %a = ttg.local_alloc %ca : (tensor<128x32xi8, #blocked32>) -> !ttg.memdesc<128x32xi8, #shared8, #smem>
    %b = ttg.local_alloc %cb : (tensor<32x32xi8, #blocked32>) -> !ttg.memdesc<32x32xi8, #shared8, #smem>
    %d = ttng.tmem_alloc %c0 : (tensor<128x32xf32, #blocked32>) -> !ttg.memdesc<128x32xf32, #tmem32, #ttng.tensor_memory, mutable>
    ttng.tc_gen5_mma %a, %b, %d, %false, %true {a_type = 0 : i32, b_type = 1 : i32} : !ttg.memdesc<128x32xi8, #shared8, #smem>, !ttg.memdesc<32x32xi8, #shared8, #smem>, !ttg.memdesc<128x32xf32, #tmem32, #ttng.tensor_memory, mutable>
    %mma = ttng.tmem_load %d : !ttg.memdesc<128x32xf32, #tmem32, #ttng.tensor_memory, mutable> -> tensor<128x32xf32, #blocked32>
    tt.return %red, %mma : tensor<128xi32, #slice1>, tensor<128x32xf32, #blocked32>
  }

  tt.func public @tgt() -> (tensor<128xi32, #slice1>, tensor<128x32xf32, #blocked32>) {
    %exp_red = arith.constant dense<7> : tensor<128xi32, #slice1>
    %exp_mma = arith.constant dense<16.0> : tensor<128x32xf32, #blocked32>
    tt.return %exp_red, %exp_mma : tensor<128xi32, #slice1>, tensor<128x32xf32, #blocked32>
  }
}
