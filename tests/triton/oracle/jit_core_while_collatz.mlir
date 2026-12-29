// Upstream Triton compiled @triton.jit kernel: python/test/unit/language/test_core.py (while loop with data-dependent branches)
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:i32:1,3,6,7 --arg=1=buf:i32:4 %s | grep -q "ORACLE_MATCH"
// RUN: %veriton-tv --passes=inline,triton-combine,canonicalize,cse %s | grep -q "Transformation seems to be correct!"
module {
  tt.func public @k_while_collatz(%in_ptr: !tt.ptr<i32>, %out_ptr: !tt.ptr<i32>) attributes {noinline = false} {
    %cst = arith.constant dense<3> : tensor<4xi32>
    %cst_0 = arith.constant dense<0> : tensor<4xi32>
    %cst_1 = arith.constant dense<1> : tensor<4xi32>
    %c1_i32 = arith.constant 1 : i32
    %c5_i32 = arith.constant 5 : i32
    %c0_i32 = arith.constant 0 : i32
    %offs = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %x = tt.splat %in_ptr : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %x_2 = tt.addptr %x, %offs : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %x_3 = tt.load %x_2 : tensor<4x!tt.ptr<i32>>
    %i:3 = scf.while (%x_4 = %x_3, %steps = %cst_0, %i_5 = %c0_i32) : (tensor<4xi32>, tensor<4xi32>, i32) -> (tensor<4xi32>, tensor<4xi32>, i32) {
      %3 = arith.cmpi slt, %i_5, %c5_i32 : i32
      scf.condition(%3) %x_4, %steps, %i_5 : tensor<4xi32>, tensor<4xi32>, i32
    } do {
    ^bb0(%x_4: tensor<4xi32>, %steps: tensor<4xi32>, %i_5: i32):
      %is_even = arith.andi %x_4, %cst_1 : tensor<4xi32>
      %is_even_6 = arith.cmpi eq, %is_even, %cst_0 : tensor<4xi32>
      %x_7 = arith.cmpi sgt, %x_4, %cst_1 : tensor<4xi32>
      %x_8 = arith.shrsi %x_4, %cst_1 : tensor<4xi32>
      %x_9 = arith.muli %x_4, %cst : tensor<4xi32>
      %x_10 = arith.addi %x_9, %cst_1 : tensor<4xi32>
      %x_11 = arith.select %is_even_6, %x_8, %x_10 : tensor<4xi1>, tensor<4xi32>
      %x_12 = arith.select %x_7, %x_11, %x_4 : tensor<4xi1>, tensor<4xi32>
      %steps_13 = arith.cmpi sgt, %x_12, %cst_1 : tensor<4xi32>
      %steps_14 = arith.select %steps_13, %cst_1, %cst_0 : tensor<4xi1>, tensor<4xi32>
      %steps_15 = arith.addi %steps, %steps_14 : tensor<4xi32>
      %i_16 = arith.addi %i_5, %c1_i32 : i32
      scf.yield %x_12, %steps_15, %i_16 : tensor<4xi32>, tensor<4xi32>, i32
    }
    %0 = tt.splat %out_ptr : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %1 = tt.addptr %0, %offs : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %2 = arith.addi %i#0, %i#1 : tensor<4xi32>
    tt.store %1, %2 : tensor<4x!tt.ptr<i32>>
    tt.return
  }
}
