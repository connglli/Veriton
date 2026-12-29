// Upstream Triton executable tests:
//   - python/test/regression/test_functional_regressions.py (test_vecmat)
//   - python/test/unit/language/test_core.py (test_gather, join/split/cat)
// Verified symbolically with veriton-exec and automatically replayed in veriton-eval.
// CHECK: Status: UB-free
module {
  tt.func public @vecmat_i32(%a: tensor<2x4xi32>, %b: tensor<2x2x4xi32>) -> tensor<2x2xi32> {
    %ae = tt.expand_dims %a {axis = 0 : i32} : tensor<2x4xi32> -> tensor<1x2x4xi32>
    %ab = tt.broadcast %ae : tensor<1x2x4xi32> -> tensor<2x2x4xi32>
    %prod = arith.muli %ab, %b : tensor<2x2x4xi32>
    %sum = "tt.reduce"(%prod) <{axis = 2 : i32}> ({
    ^bb0(%x: i32, %y: i32):
      %s = arith.addi %x, %y : i32
      tt.reduce.return %s : i32
    }) : (tensor<2x2x4xi32>) -> tensor<2x2xi32>
    %out = tt.trans %sum {order = array<i32: 1, 0>} : tensor<2x2xi32> -> tensor<2x2xi32>
    tt.return %out : tensor<2x2xi32>
  }

  tt.func public @gather_2d(%src: tensor<4x4xi32>, %idx: tensor<4x4xi32>) -> tensor<4x4xi32> {
    %c3 = arith.constant dense<3> : tensor<4x4xi32>
    %safe = arith.andi %idx, %c3 : tensor<4x4xi32>
    %out = tt.gather %src[%safe] {axis = 1 : i32} : (tensor<4x4xi32>, tensor<4x4xi32>) -> tensor<4x4xi32>
    tt.return %out : tensor<4x4xi32>
  }

  tt.func public @join_split_cat(%a: tensor<4xi32>, %b: tensor<4xi32>) -> tensor<8xi32> {
    %j = tt.join %a, %b : tensor<4xi32> -> tensor<4x2xi32>
    %s0, %s1 = tt.split %j : tensor<4x2xi32> -> tensor<4xi32>
    %swapped = tt.join %s1, %s0 : tensor<4xi32> -> tensor<4x2xi32>
    %tr = tt.trans %swapped {order = array<i32: 1, 0>} : tensor<4x2xi32> -> tensor<2x4xi32>
    %c = tt.reshape %tr : tensor<2x4xi32> -> tensor<8xi32>
    tt.return %c : tensor<8xi32>
  }
}
