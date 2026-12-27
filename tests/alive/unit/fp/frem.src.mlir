// Ported from Alive2: unit/fp/frem.opt
module {
  tt.func @t0() -> f64 {
    %a = arith.constant 1.5 : f64
    %b = arith.constant 1.0 : f64
    %r = arith.remf %a, %b : f64
    tt.return %r : f64
  }

  tt.func @t1() -> f64 {
    %a = arith.constant 0.5 : f64
    %b = arith.constant 1.0 : f64
    %r = arith.remf %a, %b : f64
    tt.return %r : f64
  }

  tt.func @t2() -> f64 {
    %a = arith.constant -4.0 : f64
    %b = arith.constant -2.0 : f64
    %r = arith.remf %a, %b : f64
    tt.return %r : f64
  }

  tt.func @t3() -> f64 {
    %a = arith.constant -4.0 : f64
    %b = arith.constant 2.0 : f64
    %r = arith.remf %a, %b : f64
    tt.return %r : f64
  }

  tt.func @t4() -> f64 {
    %a = arith.constant 3.0 : f64
    %b = arith.constant 2.0 : f64
    %r = arith.remf %a, %b : f64
    tt.return %r : f64
  }

  tt.func @t5() -> f64 {
    %a = arith.constant 5.0 : f64
    %b = arith.constant 3.0 : f64
    %r = arith.remf %a, %b : f64
    tt.return %r : f64
  }

  tt.func @t6() -> f64 {
    %a = arith.constant -5.0 : f64
    %b = arith.constant 3.0 : f64
    %r = arith.remf %a, %b : f64
    tt.return %r : f64
  }

  tt.func @t7() -> f64 {
    %a = arith.constant 5.0 : f64
    %b = arith.constant -3.0 : f64
    %r = arith.remf %a, %b : f64
    tt.return %r : f64
  }

  tt.func @t8() -> f64 {
    %a = arith.constant -5.0 : f64
    %b = arith.constant -3.0 : f64
    %r = arith.remf %a, %b : f64
    tt.return %r : f64
  }

  tt.func @rhs_zero() -> f64 {
    %a = arith.constant 1.0 : f64
    %b = arith.constant 0.0 : f64
    %r = arith.remf %a, %b : f64
    tt.return %r : f64
  }
}
