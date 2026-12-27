// Ported from Alive2: alive-tv/bugs/pr32872.srctgt.ll
// TEST-ARGS: --allow-poison-input
// ERROR: Target is more poisonous than source
module {
  tt.func public @src(%v: tensor<2xf32>) -> tensor<2xf32> {
    %z2 = arith.constant dense<0.0> : tensor<2xf32>
    %z4 = arith.constant dense<0.0> : tensor<4xf32>
    %j1 = tt.join %v, %z2 : tensor<2xf32> -> tensor<2x2xf32>
    %t1 = tt.trans %j1 {order = array<i32: 1, 0>} : tensor<2x2xf32> -> tensor<2x2xf32>
    %cat1 = tt.reshape %t1 : tensor<2x2xf32> -> tensor<4xf32>
    %idx1 = arith.constant dense<[2, 2, 0, 1]> : tensor<4xi32>
    %tmp1 = tt.gather %cat1[%idx1] {axis = 0 : i32} : (tensor<4xf32>, tensor<4xi32>) -> tensor<4xf32>
    %j2 = tt.join %z4, %tmp1 : tensor<4xf32> -> tensor<4x2xf32>
    %t2 = tt.trans %j2 {order = array<i32: 1, 0>} : tensor<4x2xf32> -> tensor<2x4xf32>
    %cat2 = tt.reshape %t2 : tensor<2x4xf32> -> tensor<8xf32>
    %idx2 = arith.constant dense<[4, 5]> : tensor<2xi32>
    %tmp4 = tt.gather %cat2[%idx2] {axis = 0 : i32} : (tensor<8xf32>, tensor<2xi32>) -> tensor<2xf32>
    tt.return %tmp4 : tensor<2xf32>
  }
  tt.func public @tgt(%v: tensor<2xf32>) -> tensor<2xf32> {
    tt.return %v : tensor<2xf32>
  }
}
