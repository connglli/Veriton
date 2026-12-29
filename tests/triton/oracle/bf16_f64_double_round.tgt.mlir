// Buggy target: double-rounds f64 -> f32 -> bf16, dropping the 2^-40 tie-breaker.
module {
  tt.func public @k_f64_bf16(%in_ptr: !tt.ptr<f64>, %out_ptr: !tt.ptr<bf16>) {
    %off = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %ib = tt.splat %in_ptr : !tt.ptr<f64> -> tensor<4x!tt.ptr<f64>>
    %ip = tt.addptr %ib, %off : tensor<4x!tt.ptr<f64>>, tensor<4xi32>
    %x = tt.load %ip : tensor<4x!tt.ptr<f64>>
    %mid = arith.truncf %x : tensor<4xf64> to tensor<4xf32>
    %r = arith.truncf %mid : tensor<4xf32> to tensor<4xbf16>
    %ob = tt.splat %out_ptr : !tt.ptr<bf16> -> tensor<4x!tt.ptr<bf16>>
    %op = tt.addptr %ob, %off : tensor<4x!tt.ptr<bf16>>, tensor<4xi32>
    tt.store %op, %r : tensor<4x!tt.ptr<bf16>>
    tt.return
  }
}
