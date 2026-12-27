// Ported from Alive2: alive-tv/vector/vector-splice-left-const.srctgt.ll
// TEST-ARGS: --allow-poison-input
module {
  tt.func public @src(%a: tensor<4xi32>, %b: tensor<4xi32>) -> tensor<4xi32> {
    %j = tt.join %a, %b : tensor<4xi32> -> tensor<4x2xi32>
    %t = tt.trans %j {order = array<i32: 1, 0>} : tensor<4x2xi32> -> tensor<2x4xi32>
    %ab = tt.reshape %t : tensor<2x4xi32> -> tensor<8xi32>
    %rng = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %c1 = arith.constant dense<1> : tensor<4xi32>
    %idx = arith.addi %rng, %c1 : tensor<4xi32>
    %r = tt.gather %ab[%idx] {axis = 0 : i32} : (tensor<8xi32>, tensor<4xi32>) -> tensor<4xi32>
    tt.return %r : tensor<4xi32>
  }
  tt.func public @tgt(%a: tensor<4xi32>, %b: tensor<4xi32>) -> tensor<4xi32> {
    %j = tt.join %a, %b : tensor<4xi32> -> tensor<4x2xi32>
    %t = tt.trans %j {order = array<i32: 1, 0>} : tensor<4x2xi32> -> tensor<2x4xi32>
    %ab = tt.reshape %t : tensor<2x4xi32> -> tensor<8xi32>
    %idx = arith.constant dense<[1, 2, 3, 4]> : tensor<4xi32>
    %r = tt.gather %ab[%idx] {axis = 0 : i32} : (tensor<8xi32>, tensor<4xi32>) -> tensor<4xi32>
    tt.return %r : tensor<4xi32>
  }
}
