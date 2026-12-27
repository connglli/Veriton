// Paired target for shufflevector1.src.mlir
module {
  tt.func @reverse4() -> tensor<4xi4> {
    %r = arith.constant dense<[6, 4, 5, 3]> : tensor<4xi4>
    tt.return %r : tensor<4xi4>
  }

  tt.func @dup_lane() -> tensor<4xi4> {
    %r = arith.constant dense<[5, 5, 6, 3]> : tensor<4xi4>
    tt.return %r : tensor<4xi4>
  }
}
