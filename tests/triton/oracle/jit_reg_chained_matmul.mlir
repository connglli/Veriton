// Upstream Triton compiled @triton.jit kernel: python/test/regression/test_functional_regressions.py (issue #1601 chained FP16 matmul)
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:f16:1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0 --arg=1=buf:f16:0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25,0.5,-1.0,2.0,0.25 --arg=2=buf:f16:1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0,1.0,0.5,-1.0,2.0 --arg=3=buf:f16:256 --arg=4=i32:16 --arg=5=i32:16 %s | grep -q "ORACLE_MATCH"
// RUN: %veriton-tv --passes=inline,triton-combine,canonicalize,cse %s | grep -q "Transformation seems to be correct!"
module {
  tt.func public @k_chained_matmul_small(%A: !tt.ptr<f16>, %B: !tt.ptr<f16>, %C: !tt.ptr<f16>, %out: !tt.ptr<f16>, %m: i32, %n: i32) attributes {noinline = false} {
    %c0_i32 = arith.constant 0 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<16x16xf16>
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<16x16xf32>
    %cst_1 = arith.constant dense<16> : tensor<16x1xi32>
    %c16_i32 = arith.constant 16 : i32
    %a_tile = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32>
    %a_tile_2 = tt.expand_dims %a_tile {axis = 1 : i32} : tensor<16xi32> -> tensor<16x1xi32>
    %a_tile_3 = arith.muli %a_tile_2, %cst_1 : tensor<16x1xi32>
    %a_tile_4 = tt.expand_dims %a_tile {axis = 0 : i32} : tensor<16xi32> -> tensor<1x16xi32>
    %a_tile_5 = tt.broadcast %a_tile_3 : tensor<16x1xi32> -> tensor<16x16xi32>
    %a_tile_6 = tt.broadcast %a_tile_4 : tensor<1x16xi32> -> tensor<16x16xi32>
    %a_tile_7 = arith.addi %a_tile_5, %a_tile_6 : tensor<16x16xi32>
    %a = arith.muli %m, %c16_i32 : i32
    %a_8 = tt.splat %a : i32 -> tensor<16x16xi32>
    %a_9 = arith.cmpi slt, %a_tile_7, %a_8 : tensor<16x16xi32>
    %a_10 = tt.splat %A : !tt.ptr<f16> -> tensor<16x16x!tt.ptr<f16>>
    %a_11 = tt.addptr %a_10, %a_tile_7 : tensor<16x16x!tt.ptr<f16>>, tensor<16x16xi32>
    %a_12 = tt.load %a_11, %a_9, %cst : tensor<16x16x!tt.ptr<f16>>
    %acc = scf.for %start = %c0_i32 to %n step %c16_i32 iter_args(%acc_13 = %cst_0) -> (tensor<16x16xf32>)  : i32 {
      %bc_tile = tt.splat %start : i32 -> tensor<16xi32>
      %bc_tile_14 = arith.addi %bc_tile, %a_tile : tensor<16xi32>
      %bc_tile_15 = tt.expand_dims %bc_tile_14 {axis = 1 : i32} : tensor<16xi32> -> tensor<16x1xi32>
      %bc_tile_16 = arith.muli %bc_tile_15, %cst_1 : tensor<16x1xi32>
      %bc_tile_17 = tt.broadcast %bc_tile_16 : tensor<16x1xi32> -> tensor<16x16xi32>
      %bc_tile_18 = arith.addi %bc_tile_17, %a_tile_6 : tensor<16x16xi32>
      %b = arith.muli %n, %c16_i32 : i32
      %b_19 = tt.splat %b : i32 -> tensor<16x16xi32>
      %b_20 = arith.cmpi slt, %bc_tile_18, %b_19 : tensor<16x16xi32>
      %b_21 = tt.splat %B : !tt.ptr<f16> -> tensor<16x16x!tt.ptr<f16>>
      %b_22 = tt.addptr %b_21, %bc_tile_18 : tensor<16x16x!tt.ptr<f16>>, tensor<16x16xi32>
      %b_23 = tt.load %b_22, %b_20, %cst : tensor<16x16x!tt.ptr<f16>>
      %inter = tt.trans %b_23 {order = array<i32: 1, 0>} : tensor<16x16xf16> -> tensor<16x16xf16>
      %inter_24 = tt.dot %a_12, %inter, %cst_0, inputPrecision = tf32 : tensor<16x16xf16> * tensor<16x16xf16> -> tensor<16x16xf32>
      %imask = tt.splat %n : i32 -> tensor<16xi32>
      %imask_25 = arith.cmpi slt, %bc_tile_14, %imask : tensor<16xi32>
      %imask_26 = tt.expand_dims %imask_25 {axis = 0 : i32} : tensor<16xi1> -> tensor<1x16xi1>
      %imask_27 = tt.splat %m : i32 -> tensor<16xi32>
      %imask_28 = arith.cmpi slt, %a_tile, %imask_27 : tensor<16xi32>
      %imask_29 = tt.expand_dims %imask_28 {axis = 1 : i32} : tensor<16xi1> -> tensor<16x1xi1>
      %imask_30 = tt.broadcast %imask_26 : tensor<1x16xi1> -> tensor<16x16xi1>
      %imask_31 = tt.broadcast %imask_29 : tensor<16x1xi1> -> tensor<16x16xi1>
      %imask_32 = arith.andi %imask_30, %imask_31 : tensor<16x16xi1>
      %inter_33 = arith.select %imask_32, %inter_24, %cst_0 : tensor<16x16xi1>, tensor<16x16xf32>
      %c = tt.splat %C : !tt.ptr<f16> -> tensor<16x16x!tt.ptr<f16>>
      %c_34 = tt.addptr %c, %bc_tile_18 : tensor<16x16x!tt.ptr<f16>>, tensor<16x16xi32>
      %c_35 = tt.load %c_34, %b_20, %cst : tensor<16x16x!tt.ptr<f16>>
      %acc_36 = arith.truncf %inter_33 : tensor<16x16xf32> to tensor<16x16xf16>
      %acc_37 = tt.dot %acc_36, %c_35, %acc_13, inputPrecision = tf32 : tensor<16x16xf16> * tensor<16x16xf16> -> tensor<16x16xf32>
      scf.yield %acc_37 : tensor<16x16xf32>
    }
    %0 = tt.splat %out : !tt.ptr<f16> -> tensor<16x16x!tt.ptr<f16>>
    %1 = tt.addptr %0, %a_tile_7 : tensor<16x16x!tt.ptr<f16>>, tensor<16x16xi32>
    %2 = arith.truncf %acc : tensor<16x16xf32> to tensor<16x16xf16>
    tt.store %1, %2, %a_9 : tensor<16x16x!tt.ptr<f16>>
    tt.return
  }
}
