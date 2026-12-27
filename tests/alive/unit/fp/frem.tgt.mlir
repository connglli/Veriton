// Paired target for frem.src.mlir
module {
  tt.func @t0() -> f64 {
    %r = arith.constant 0.5 : f64
    tt.return %r : f64
  }

  tt.func @t1() -> f64 {
    %r = arith.constant 0.5 : f64
    tt.return %r : f64
  }

  tt.func @t2() -> f64 {
    %r = arith.constant -0.0 : f64
    tt.return %r : f64
  }

  tt.func @t3() -> f64 {
    %r = arith.constant -0.0 : f64
    tt.return %r : f64
  }

  tt.func @t4() -> f64 {
    %r = arith.constant 1.0 : f64
    tt.return %r : f64
  }

  tt.func @t5() -> f64 {
    %r = arith.constant 2.0 : f64
    tt.return %r : f64
  }

  tt.func @t6() -> f64 {
    %r = arith.constant -2.0 : f64
    tt.return %r : f64
  }

  tt.func @t7() -> f64 {
    %r = arith.constant 2.0 : f64
    tt.return %r : f64
  }

  tt.func @t8() -> f64 {
    %r = arith.constant -2.0 : f64
    tt.return %r : f64
  }

  tt.func @rhs_zero() -> f64 {
    %z = arith.constant 0.0 : f64
    %nan = arith.divf %z, %z : f64
    tt.return %nan : f64
  }
}
