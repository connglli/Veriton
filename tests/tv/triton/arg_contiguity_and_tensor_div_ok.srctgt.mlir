// Sound: tt.contiguity on 1D int tensor, multi-dim DenseElementsAttr tt.divisibility, and float tt.constancy.
module {
  tt.func public @src(
      %x: tensor<4xi32> {tt.contiguity = 4 : i32},
      %y: tensor<2x2xi32> {tt.divisibility = dense<[4, 8]> : tensor<2xi32>},
      %z: tensor<4xf32> {tt.constancy = 4 : i32}) -> (tensor<4xi32>, tensor<2x2xi32>, tensor<4xf32>) {
    %c0 = arith.constant dense<0> : tensor<4xi32>
    %g0 = tt.gather %x[%c0] {axis = 0 : i32} : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi32>
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %rebuilt = arith.addi %g0, %r : tensor<4xi32>
    %c3 = arith.constant dense<3> : tensor<2x2xi32>
    %rem = arith.andi %y, %c3 : tensor<2x2xi32>
    %gz = tt.gather %z[%c0] {axis = 0 : i32} : (tensor<4xf32>, tensor<4xi32>) -> tensor<4xf32>
    tt.return %rebuilt, %rem, %gz : tensor<4xi32>, tensor<2x2xi32>, tensor<4xf32>
  }
  tt.func public @tgt(
      %x: tensor<4xi32> {tt.contiguity = 4 : i32},
      %y: tensor<2x2xi32> {tt.divisibility = dense<[4, 8]> : tensor<2xi32>},
      %z: tensor<4xf32> {tt.constancy = 4 : i32}) -> (tensor<4xi32>, tensor<2x2xi32>, tensor<4xf32>) {
    %z0 = arith.constant dense<0> : tensor<2x2xi32>
    tt.return %x, %z0, %z : tensor<4xi32>, tensor<2x2xi32>, tensor<4xf32>
  }
}
