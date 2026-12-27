// Ported from Alive2: unit/abs/const-folds.opt
module {
  tt.func @t0() -> i8 {
    %c = arith.constant 0 : i8
    %r = math.absi %c : i8
    tt.return %r : i8
  }

  tt.func @t1() -> i8 {
    %c = arith.constant 127 : i8
    %r = math.absi %c : i8
    tt.return %r : i8
  }

  tt.func @t2() -> i8 {
    %c = arith.constant -128 : i8
    %r = math.absi %c : i8
    tt.return %r : i8
  }

  tt.func @t3() -> i8 {
    %c = arith.constant -64 : i8
    %r = math.absi %c : i8
    tt.return %r : i8
  }
}
