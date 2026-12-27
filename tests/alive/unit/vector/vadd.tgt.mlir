// Paired target for vadd.src.mlir
module {
  tt.func @add_i4() -> tensor<2xi4> {
    %r = arith.constant dense<[6, 1]> : tensor<2xi4>
    tt.return %r : tensor<2xi4>
  }

  tt.func @add_i8() -> tensor<2xi8> {
    %r = arith.constant dense<[6, 17]> : tensor<2xi8>
    tt.return %r : tensor<2xi8>
  }
}
