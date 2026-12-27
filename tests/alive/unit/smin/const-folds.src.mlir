// Ported from Alive2: unit/smin/const-folds.opt
module {
  tt.func @t0() -> i8 {
    %a = arith.constant 0 : i8
    %b = arith.constant 127 : i8
    %r = arith.minsi %a, %b : i8
    tt.return %r : i8
  }

  tt.func @t1() -> i8 {
    %a = arith.constant 127 : i8
    %b = arith.constant 0 : i8
    %r = arith.minsi %a, %b : i8
    tt.return %r : i8
  }

  tt.func @t2() -> i8 {
    %a = arith.constant -128 : i8
    %b = arith.constant 0 : i8
    %r = arith.minsi %a, %b : i8
    tt.return %r : i8
  }

  tt.func @t3() -> i8 {
    %a = arith.constant 0 : i8
    %b = arith.constant -128 : i8
    %r = arith.minsi %a, %b : i8
    tt.return %r : i8
  }

  tt.func @t4() -> i8 {
    %a = arith.constant 64 : i8
    %b = arith.constant 127 : i8
    %r = arith.minsi %a, %b : i8
    tt.return %r : i8
  }

  tt.func @t5() -> i8 {
    %a = arith.constant -128 : i8
    %b = arith.constant -96 : i8
    %r = arith.minsi %a, %b : i8
    tt.return %r : i8
  }

  tt.func @t6() -> i8 {
    %a = arith.constant -128 : i8
    %b = arith.constant 127 : i8
    %r = arith.minsi %a, %b : i8
    tt.return %r : i8
  }

  tt.func @t7() -> i8 {
    %a = arith.constant 127 : i8
    %b = arith.constant 127 : i8
    %r = arith.minsi %a, %b : i8
    tt.return %r : i8
  }

  tt.func @t8() -> i8 {
    %a = arith.constant -128 : i8
    %b = arith.constant -128 : i8
    %r = arith.minsi %a, %b : i8
    tt.return %r : i8
  }
}
