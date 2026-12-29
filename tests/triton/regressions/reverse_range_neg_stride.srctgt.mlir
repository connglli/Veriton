// Upstream Triton regression: python/test/regression/test_functional_regressions.py (test_reverse_range)
// Negative-stride load (in_ptr + (8 - arange(0, 8))) must not be rewritten as
// forward contiguous access (in_ptr + arange(1, 9)).
// ERROR: Value mismatch
module {
  tt.func public @src(%in_ptr: !tt.ptr<f32>) -> tensor<8xf32> {
    %c8 = arith.constant dense<8> : tensor<8xi32>
    %r = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
    %off = arith.subi %c8, %r : tensor<8xi32>
    %bp = tt.splat %in_ptr : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
    %ptrs = tt.addptr %bp, %off : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
    %v = tt.load %ptrs : tensor<8x!tt.ptr<f32>>
    tt.return %v : tensor<8xf32>
  }

  tt.func public @tgt(%in_ptr: !tt.ptr<f32>) -> tensor<8xf32> {
    %r = tt.make_range {start = 1 : i32, end = 9 : i32} : tensor<8xi32>
    %bp = tt.splat %in_ptr : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
    %ptrs = tt.addptr %bp, %r : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
    %v = tt.load %ptrs : tensor<8x!tt.ptr<f32>>
    tt.return %v : tensor<8xf32>
  }
}
