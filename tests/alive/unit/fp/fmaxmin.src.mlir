// Ported from Alive2: unit/fp/fmaxmin.opt
module {
  tt.func @maxnum_const() -> f32 {
    %a = arith.constant 1.0 : f32
    %b = arith.constant 3.0 : f32
    %r = arith.maxnumf %a, %b : f32
    tt.return %r : f32
  }

  tt.func @minnum_const() -> f32 {
    %a = arith.constant 1.0 : f32
    %b = arith.constant 3.0 : f32
    %r = arith.minnumf %a, %b : f32
    tt.return %r : f32
  }

  tt.func @maxnum_lhs_nan() -> f32 {
    %z = arith.constant 0.0 : f32
    %nan = arith.divf %z, %z : f32
    %c3 = arith.constant 3.0 : f32
    %r = arith.maxnumf %nan, %c3 : f32
    tt.return %r : f32
  }

  tt.func @maxnum_rhs_nan() -> f32 {
    %z = arith.constant 0.0 : f32
    %nan = arith.divf %z, %z : f32
    %c3 = arith.constant 3.0 : f32
    %r = arith.maxnumf %c3, %nan : f32
    tt.return %r : f32
  }

  tt.func @minnum_lhs_nan() -> f32 {
    %z = arith.constant 0.0 : f32
    %nan = arith.divf %z, %z : f32
    %c3 = arith.constant 3.0 : f32
    %r = arith.minnumf %nan, %c3 : f32
    tt.return %r : f32
  }

  tt.func @minnum_rhs_nan() -> f32 {
    %z = arith.constant 0.0 : f32
    %nan = arith.divf %z, %z : f32
    %c3 = arith.constant 3.0 : f32
    %r = arith.minnumf %c3, %nan : f32
    tt.return %r : f32
  }

  tt.func @maximum_lhs_nan() -> f32 {
    %z = arith.constant 0.0 : f32
    %nan = arith.divf %z, %z : f32
    %c3 = arith.constant 3.0 : f32
    %r = arith.maximumf %nan, %c3 : f32
    tt.return %r : f32
  }

  tt.func @minimum_rhs_nan() -> f32 {
    %z = arith.constant 0.0 : f32
    %nan = arith.divf %z, %z : f32
    %c3 = arith.constant 3.0 : f32
    %r = arith.minimumf %c3, %nan : f32
    tt.return %r : f32
  }

  tt.func @maximum_zeros() -> f32 {
    %nz = arith.constant -0.0 : f32
    %pz = arith.constant 0.0 : f32
    %r = arith.maximumf %nz, %pz : f32
    tt.return %r : f32
  }

  tt.func @minimum_zeros() -> f32 {
    %nz = arith.constant -0.0 : f32
    %pz = arith.constant 0.0 : f32
    %r = arith.minimumf %pz, %nz : f32
    tt.return %r : f32
  }
}
