// Ported from Alive2: unit/vector/shufflevector1.opt (via tt.gather)
module {
  tt.func @reverse4() -> tensor<4xi4> {
    %v = arith.constant dense<[3, 5, 4, 6]> : tensor<4xi4>
    %idx = arith.constant dense<[3, 2, 1, 0]> : tensor<4xi32>
    %r = tt.gather %v[%idx] {axis = 0 : i32} : (tensor<4xi4>, tensor<4xi32>) -> tensor<4xi4>
    tt.return %r : tensor<4xi4>
  }

  tt.func @dup_lane() -> tensor<4xi4> {
    %v = arith.constant dense<[3, 5, 4, 6]> : tensor<4xi4>
    %idx = arith.constant dense<[1, 1, 3, 0]> : tensor<4xi32>
    %r = tt.gather %v[%idx] {axis = 0 : i32} : (tensor<4xi4>, tensor<4xi32>) -> tensor<4xi4>
    tt.return %r : tensor<4xi4>
  }
}
