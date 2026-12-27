// Ported from Alive2: alive-tv/vector/interleave/interleave2-shuffle.srctgt.ll
// TEST-ARGS: --allow-poison-input
module {
  tt.func public @src(%a: tensor<4xi16>, %b: tensor<4xi16>) -> tensor<8xi16> {
    %j = tt.join %a, %b : tensor<4xi16> -> tensor<4x2xi16>
    %r = tt.reshape %j : tensor<4x2xi16> -> tensor<8xi16>
    tt.return %r : tensor<8xi16>
  }
  tt.func public @tgt(%a: tensor<4xi16>, %b: tensor<4xi16>) -> tensor<8xi16> {
    %j = tt.join %a, %b : tensor<4xi16> -> tensor<4x2xi16>
    %t = tt.trans %j {order = array<i32: 1, 0>} : tensor<4x2xi16> -> tensor<2x4xi16>
    %ab = tt.reshape %t : tensor<2x4xi16> -> tensor<8xi16>
    %idx = arith.constant dense<[0, 4, 1, 5, 2, 6, 3, 7]> : tensor<8xi32>
    %r = tt.gather %ab[%idx] {axis = 0 : i32} : (tensor<8xi16>, tensor<8xi32>) -> tensor<8xi16>
    tt.return %r : tensor<8xi16>
  }
}
