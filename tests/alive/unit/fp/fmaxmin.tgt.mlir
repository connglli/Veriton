// Paired target for fmaxmin.src.mlir
module {
  tt.func @maxnum_const() -> f32 {
    %r = arith.constant 3.0 : f32
    tt.return %r : f32
  }

  tt.func @minnum_const() -> f32 {
    %r = arith.constant 1.0 : f32
    tt.return %r : f32
  }

  tt.func @maxnum_lhs_nan() -> f32 {
    %r = arith.constant 3.0 : f32
    tt.return %r : f32
  }

  tt.func @maxnum_rhs_nan() -> f32 {
    %r = arith.constant 3.0 : f32
    tt.return %r : f32
  }

  tt.func @minnum_lhs_nan() -> f32 {
    %r = arith.constant 3.0 : f32
    tt.return %r : f32
  }

  tt.func @minnum_rhs_nan() -> f32 {
    %r = arith.constant 3.0 : f32
    tt.return %r : f32
  }

  tt.func @maximum_lhs_nan() -> f32 {
    %z = arith.constant 0.0 : f32
    %nan = arith.divf %z, %z : f32
    tt.return %nan : f32
  }

  tt.func @minimum_rhs_nan() -> f32 {
    %z = arith.constant 0.0 : f32
    %nan = arith.divf %z, %z : f32
    tt.return %nan : f32
  }

  tt.func @maximum_zeros() -> f32 {
    %r = arith.constant 0.0 : f32
    tt.return %r : f32
  }

  tt.func @minimum_zeros() -> f32 {
    %r = arith.constant -0.0 : f32
    tt.return %r : f32
  }
}
