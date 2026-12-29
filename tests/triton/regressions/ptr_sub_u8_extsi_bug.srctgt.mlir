// Upstream Triton regression: python/test/unit/language/test_core.py (test_ptr_sub_unsigned_offset)
// Subtracting an unsigned i8 offset from a pointer must zero-extend (extui);
// sign-extending (extsi) turns offsets >= 128 into positive additions.
// ERROR: Value mismatch
module {
  tt.func public @src(%base: !tt.ptr<f32>, %off: tensor<4xi8>) -> tensor<4x!tt.ptr<f32>> {
    %c300 = arith.constant dense<300> : tensor<4xi32>
    %u = arith.extui %off : tensor<4xi8> to tensor<4xi32>
    %d = arith.subi %c300, %u : tensor<4xi32>
    %bp = tt.splat %base : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %p = tt.addptr %bp, %d : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    tt.return %p : tensor<4x!tt.ptr<f32>>
  }

  tt.func public @tgt(%base: !tt.ptr<f32>, %off: tensor<4xi8>) -> tensor<4x!tt.ptr<f32>> {
    %c300 = arith.constant dense<300> : tensor<4xi32>
    %s = arith.extsi %off : tensor<4xi8> to tensor<4xi32>
    %d = arith.subi %c300, %s : tensor<4xi32>
    %bp = tt.splat %base : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %p = tt.addptr %bp, %d : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    tt.return %p : tensor<4x!tt.ptr<f32>>
  }
}
