// Upstream Triton regression: python/test/unit/language/test_core.py (test_gather)
// tt.gather along axis=0 vs axis=1 gathers along the wrong dimension.
// ERROR: Value mismatch
module {
  tt.func public @src(%src: tensor<4x4xi32>, %idx: tensor<4x4xi32>) -> tensor<4x4xi32> {
    %c3 = arith.constant dense<3> : tensor<4x4xi32>
    %safe = arith.andi %idx, %c3 : tensor<4x4xi32>
    %r = tt.gather %src[%safe] {axis = 1 : i32} : (tensor<4x4xi32>, tensor<4x4xi32>) -> tensor<4x4xi32>
    tt.return %r : tensor<4x4xi32>
  }

  tt.func public @tgt(%src: tensor<4x4xi32>, %idx: tensor<4x4xi32>) -> tensor<4x4xi32> {
    %c3 = arith.constant dense<3> : tensor<4x4xi32>
    %safe = arith.andi %idx, %c3 : tensor<4x4xi32>
    %r = tt.gather %src[%safe] {axis = 0 : i32} : (tensor<4x4xi32>, tensor<4x4xi32>) -> tensor<4x4xi32>
    tt.return %r : tensor<4x4xi32>
  }
}
