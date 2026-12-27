// Ported from Alive2: alive-tv/vector/vector-splice-oob-poison.srctgt.ll
// TEST-ARGS: --allow-poison-input
// Offset > N yields poison.
module {
  tt.func public @src(%a: tensor<4xi32>, %b: tensor<4xi32>) -> tensor<4xi32> {
    %j = tt.join %a, %b : tensor<4xi32> -> tensor<4x2xi32>
    %t = tt.trans %j {order = array<i32: 1, 0>} : tensor<4x2xi32> -> tensor<2x4xi32>
    %ab = tt.reshape %t : tensor<2x4xi32> -> tensor<8xi32>
    %c5 = arith.constant 5 : i32
    %c4 = arith.constant 4 : i32
    %ok = arith.cmpi ule, %c5, %c4 : i32
    %rng = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %s5 = tt.splat %c5 : i32 -> tensor<4xi32>
    %idx = arith.addi %rng, %s5 : tensor<4xi32>
    %g = tt.gather %ab[%idx] {axis = 0 : i32} : (tensor<8xi32>, tensor<4xi32>) -> tensor<4xi32>
    %p = ub.poison : tensor<4xi32>
    %r = arith.select %ok, %g, %p : tensor<4xi32>
    tt.return %r : tensor<4xi32>
  }
  tt.func public @tgt(%a: tensor<4xi32>, %b: tensor<4xi32>) -> tensor<4xi32> {
    %p = ub.poison : tensor<4xi32>
    tt.return %p : tensor<4xi32>
  }
}
