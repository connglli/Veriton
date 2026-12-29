// Upstream Triton compiled @triton.jit kernel: python/tutorials/03-matrix-multiplication.py (tiled FP16 matmul with default inputPrecision = tf32)
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:f16:1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0 --arg=1=buf:f16:0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25 --arg=2=buf:f32:256 --arg=3=i32:16 --arg=4=i32:16 --arg=5=i32:16 %s | grep -q "ORACLE_MATCH"
// RUN: %veriton-tv --passes=inline,triton-combine,canonicalize,cse %s | grep -q "Transformation seems to be correct!"
module {
  tt.func public @k_matmul_tiled(%a_ptr: !tt.ptr<f16>, %b_ptr: !tt.ptr<f16>, %c_ptr: !tt.ptr<f32>, %M: i32, %N: i32, %K: i32) attributes {noinline = false} {
    %c15_i32 = arith.constant 15 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<16x16xf16>
    %c1_i32 = arith.constant 1 : i32
    %c0_i32 = arith.constant 0 : i32
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<16x16xf32>
    %c16_i32 = arith.constant 16 : i32
    %offs_m = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32>
    %0 = arith.addi %K, %c15_i32 : i32
    %1 = arith.divsi %0, %c16_i32 : i32
    %acc = scf.for %k = %c0_i32 to %1 step %c1_i32 iter_args(%acc_1 = %cst_0) -> (tensor<16x16xf32>)  : i32 {
      %a = tt.expand_dims %offs_m {axis = 1 : i32} : tensor<16xi32> -> tensor<16x1xi32>
      %a_2 = tt.splat %M : i32 -> tensor<16x1xi32>
      %a_3 = arith.cmpi slt, %a, %a_2 : tensor<16x1xi32>
      %a_4 = arith.muli %k, %c16_i32 : i32
      %a_5 = tt.splat %a_4 : i32 -> tensor<16xi32>
      %a_6 = arith.addi %a_5, %offs_m : tensor<16xi32>
      %a_7 = tt.expand_dims %a_6 {axis = 0 : i32} : tensor<16xi32> -> tensor<1x16xi32>
      %a_8 = tt.splat %K : i32 -> tensor<1x16xi32>
      %a_9 = arith.cmpi slt, %a_7, %a_8 : tensor<1x16xi32>
      %a_10 = tt.broadcast %a_3 : tensor<16x1xi1> -> tensor<16x16xi1>
      %a_11 = tt.broadcast %a_9 : tensor<1x16xi1> -> tensor<16x16xi1>
      %a_12 = arith.andi %a_10, %a_11 : tensor<16x16xi1>
      %a_13 = tt.splat %K : i32 -> tensor<16x1xi32>
      %a_14 = arith.muli %a, %a_13 : tensor<16x1xi32>
      %a_15 = tt.splat %a_ptr : !tt.ptr<f16> -> tensor<16x1x!tt.ptr<f16>>
      %a_16 = tt.addptr %a_15, %a_14 : tensor<16x1x!tt.ptr<f16>>, tensor<16x1xi32>
      %a_17 = tt.broadcast %a_16 : tensor<16x1x!tt.ptr<f16>> -> tensor<16x16x!tt.ptr<f16>>
      %a_18 = tt.broadcast %a_7 : tensor<1x16xi32> -> tensor<16x16xi32>
      %a_19 = tt.addptr %a_17, %a_18 : tensor<16x16x!tt.ptr<f16>>, tensor<16x16xi32>
      %a_20 = tt.load %a_19, %a_12, %cst : tensor<16x16x!tt.ptr<f16>>
      %b = tt.expand_dims %a_6 {axis = 1 : i32} : tensor<16xi32> -> tensor<16x1xi32>
      %b_21 = arith.cmpi slt, %b, %a_13 : tensor<16x1xi32>
      %b_22 = tt.expand_dims %offs_m {axis = 0 : i32} : tensor<16xi32> -> tensor<1x16xi32>
      %b_23 = tt.splat %N : i32 -> tensor<1x16xi32>
      %b_24 = arith.cmpi slt, %b_22, %b_23 : tensor<1x16xi32>
      %b_25 = tt.broadcast %b_21 : tensor<16x1xi1> -> tensor<16x16xi1>
      %b_26 = tt.broadcast %b_24 : tensor<1x16xi1> -> tensor<16x16xi1>
      %b_27 = arith.andi %b_25, %b_26 : tensor<16x16xi1>
      %b_28 = tt.splat %N : i32 -> tensor<16x1xi32>
      %b_29 = arith.muli %b, %b_28 : tensor<16x1xi32>
      %b_30 = tt.splat %b_ptr : !tt.ptr<f16> -> tensor<16x1x!tt.ptr<f16>>
      %b_31 = tt.addptr %b_30, %b_29 : tensor<16x1x!tt.ptr<f16>>, tensor<16x1xi32>
      %b_32 = tt.broadcast %b_31 : tensor<16x1x!tt.ptr<f16>> -> tensor<16x16x!tt.ptr<f16>>
      %b_33 = tt.broadcast %b_22 : tensor<1x16xi32> -> tensor<16x16xi32>
      %b_34 = tt.addptr %b_32, %b_33 : tensor<16x16x!tt.ptr<f16>>, tensor<16x16xi32>
      %b_35 = tt.load %b_34, %b_27, %cst : tensor<16x16x!tt.ptr<f16>>
      %acc_36 = tt.dot %a_20, %b_35, %acc_1, inputPrecision = tf32 : tensor<16x16xf16> * tensor<16x16xf16> -> tensor<16x16xf32>
      scf.yield %acc_36 : tensor<16x16xf32>
    }
    %2 = tt.expand_dims %offs_m {axis = 1 : i32} : tensor<16xi32> -> tensor<16x1xi32>
    %3 = tt.splat %M : i32 -> tensor<16x1xi32>
    %4 = arith.cmpi slt, %2, %3 : tensor<16x1xi32>
    %5 = tt.expand_dims %offs_m {axis = 0 : i32} : tensor<16xi32> -> tensor<1x16xi32>
    %6 = tt.splat %N : i32 -> tensor<1x16xi32>
    %7 = arith.cmpi slt, %5, %6 : tensor<1x16xi32>
    %8 = tt.broadcast %4 : tensor<16x1xi1> -> tensor<16x16xi1>
    %9 = tt.broadcast %7 : tensor<1x16xi1> -> tensor<16x16xi1>
    %10 = arith.andi %8, %9 : tensor<16x16xi1>
    %11 = tt.splat %N : i32 -> tensor<16x1xi32>
    %12 = arith.muli %2, %11 : tensor<16x1xi32>
    %13 = tt.splat %c_ptr : !tt.ptr<f32> -> tensor<16x1x!tt.ptr<f32>>
    %14 = tt.addptr %13, %12 : tensor<16x1x!tt.ptr<f32>>, tensor<16x1xi32>
    %15 = tt.broadcast %14 : tensor<16x1x!tt.ptr<f32>> -> tensor<16x16x!tt.ptr<f32>>
    %16 = tt.broadcast %5 : tensor<1x16xi32> -> tensor<16x16xi32>
    %17 = tt.addptr %15, %16 : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xi32>
    tt.store %17, %acc, %10 : tensor<16x16x!tt.ptr<f32>>
    tt.return
  }
}
