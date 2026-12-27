// Ported from Alive2: alive-tv/vector/vector-splice-right-const.srctgt.ll
// TEST-ARGS: --allow-poison-input
module {
  tt.func public @src(%a: tensor<4xi32>, %b: tensor<4xi32>) -> tensor<4xi32> {
    %j = tt.join %a, %b : tensor<4xi32> -> tensor<4x2xi32>
    %t = tt.trans %j {order = array<i32: 1, 0>} : tensor<4x2xi32> -> tensor<2x4xi32>
    %ab = tt.reshape %t : tensor<2x4xi32> -> tensor<8xi32>
    %rng = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %c4 = arith.constant 4 : i32
    %c1 = arith.constant 1 : i32
    %off = arith.subi %c4, %c1 : i32
    %soff = tt.splat %off : i32 -> tensor<4xi32>
    %idx = arith.addi %rng, %soff : tensor<4xi32>
    %r = tt.gather %ab[%idx] {axis = 0 : i32} : (tensor<8xi32>, tensor<4xi32>) -> tensor<4xi32>
    tt.return %r : tensor<4xi32>
  }
  tt.func public @tgt(%a: tensor<4xi32>, %b: tensor<4xi32>) -> tensor<4xi32> {
    %j = tt.join %a, %b : tensor<4xi32> -> tensor<4x2xi32>
    %t = tt.trans %j {order = array<i32: 1, 0>} : tensor<4x2xi32> -> tensor<2x4xi32>
    %ab = tt.reshape %t : tensor<2x4xi32> -> tensor<8xi32>
    %idx = arith.constant dense<[3, 4, 5, 6]> : tensor<4xi32>
    %r = tt.gather %ab[%idx] {axis = 0 : i32} : (tensor<8xi32>, tensor<4xi32>) -> tensor<4xi32>
    tt.return %r : tensor<4xi32>
  }
}
