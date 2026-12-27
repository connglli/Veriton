// Ported from Alive2: alive-tv/vector/vector-splice-var.srctgt.ll
// TEST-ARGS: --allow-poison-input
// left(a, b, k) == right(a, b, N - k), including when k > N (both poison).
module {
  tt.func public @src(%a: tensor<4xf32>, %b: tensor<4xf32>, %k: i32) -> tensor<4xf32> {
    %j = tt.join %a, %b : tensor<4xf32> -> tensor<4x2xf32>
    %t = tt.trans %j {order = array<i32: 1, 0>} : tensor<4x2xf32> -> tensor<2x4xf32>
    %ab = tt.reshape %t : tensor<2x4xf32> -> tensor<8xf32>
    %c4 = arith.constant 4 : i32
    %ok = arith.cmpi ule, %k, %c4 : i32
    %rng = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %sk = tt.splat %k : i32 -> tensor<4xi32>
    %idx = arith.addi %rng, %sk : tensor<4xi32>
    %g = tt.gather %ab[%idx] {axis = 0 : i32} : (tensor<8xf32>, tensor<4xi32>) -> tensor<4xf32>
    %p = ub.poison : tensor<4xf32>
    %r = arith.select %ok, %g, %p : tensor<4xf32>
    tt.return %r : tensor<4xf32>
  }
  tt.func public @tgt(%a: tensor<4xf32>, %b: tensor<4xf32>, %k: i32) -> tensor<4xf32> {
    %j = tt.join %a, %b : tensor<4xf32> -> tensor<4x2xf32>
    %t = tt.trans %j {order = array<i32: 1, 0>} : tensor<4x2xf32> -> tensor<2x4xf32>
    %ab = tt.reshape %t : tensor<2x4xf32> -> tensor<8xf32>
    %c4 = arith.constant 4 : i32
    %n = arith.subi %c4, %k : i32
    %ok = arith.cmpi ule, %n, %c4 : i32
    %off = arith.subi %c4, %n : i32
    %rng = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %soff = tt.splat %off : i32 -> tensor<4xi32>
    %idx = arith.addi %rng, %soff : tensor<4xi32>
    %g = tt.gather %ab[%idx] {axis = 0 : i32} : (tensor<8xf32>, tensor<4xi32>) -> tensor<4xf32>
    %p = ub.poison : tensor<4xf32>
    %r = arith.select %ok, %g, %p : tensor<4xf32>
    tt.return %r : tensor<4xf32>
  }
}
