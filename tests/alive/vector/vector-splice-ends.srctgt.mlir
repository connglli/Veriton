// Ported from Alive2: alive-tv/vector/vector-splice-ends.srctgt.ll
// TEST-ARGS: --allow-poison-input
// left(a, b, 0) = a, left(a, b, N) = b, right(a, b, 0) = b, right(a, b, N) = a
module {
  tt.func public @src(%a: tensor<4xi16>, %b: tensor<4xi16>) -> (tensor<4xi16>, tensor<4xi16>, tensor<4xi16>, tensor<4xi16>) {
    %j = tt.join %a, %b : tensor<4xi16> -> tensor<4x2xi16>
    %t = tt.trans %j {order = array<i32: 1, 0>} : tensor<4x2xi16> -> tensor<2x4xi16>
    %ab = tt.reshape %t : tensor<2x4xi16> -> tensor<8xi16>
    %rng = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %c4 = arith.constant dense<4> : tensor<4xi32>
    %idx4 = arith.addi %rng, %c4 : tensor<4xi32>
    %l0 = tt.gather %ab[%rng] {axis = 0 : i32} : (tensor<8xi16>, tensor<4xi32>) -> tensor<4xi16>
    %l4 = tt.gather %ab[%idx4] {axis = 0 : i32} : (tensor<8xi16>, tensor<4xi32>) -> tensor<4xi16>
    %r0 = tt.gather %ab[%idx4] {axis = 0 : i32} : (tensor<8xi16>, tensor<4xi32>) -> tensor<4xi16>
    %r4 = tt.gather %ab[%rng] {axis = 0 : i32} : (tensor<8xi16>, tensor<4xi32>) -> tensor<4xi16>
    tt.return %l0, %l4, %r0, %r4 : tensor<4xi16>, tensor<4xi16>, tensor<4xi16>, tensor<4xi16>
  }
  tt.func public @tgt(%a: tensor<4xi16>, %b: tensor<4xi16>) -> (tensor<4xi16>, tensor<4xi16>, tensor<4xi16>, tensor<4xi16>) {
    tt.return %a, %b, %b, %a : tensor<4xi16>, tensor<4xi16>, tensor<4xi16>, tensor<4xi16>
  }
}
