// Paired target for reduce_fmaxmin.src.mlir
module {
  tt.func @max_const() -> f32 {
    %r = arith.constant 3.0 : f32
    tt.return %r : f32
  }

  tt.func @min_const() -> f32 {
    %r = arith.constant 1.0 : f32
    tt.return %r : f32
  }

  tt.func @max_lane0_nan() -> f32 {
    %r = arith.constant 3.0 : f32
    tt.return %r : f32
  }

  tt.func @max_lane1_nan() -> f32 {
    %r = arith.constant 3.0 : f32
    tt.return %r : f32
  }

  tt.func @min_lane0_nan() -> f32 {
    %r = arith.constant 3.0 : f32
    tt.return %r : f32
  }
}
