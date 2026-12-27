// Paired target for const-folds.src.mlir
module {
  tt.func @t0() -> i8 {
    %r = arith.constant 0 : i8
    tt.return %r : i8
  }

  tt.func @t1() -> i8 {
    %r = arith.constant 0 : i8
    tt.return %r : i8
  }

  tt.func @t2() -> i8 {
    %r = arith.constant -128 : i8
    tt.return %r : i8
  }

  tt.func @t3() -> i8 {
    %r = arith.constant -128 : i8
    tt.return %r : i8
  }

  tt.func @t4() -> i8 {
    %r = arith.constant 64 : i8
    tt.return %r : i8
  }

  tt.func @t5() -> i8 {
    %r = arith.constant -128 : i8
    tt.return %r : i8
  }

  tt.func @t6() -> i8 {
    %r = arith.constant -128 : i8
    tt.return %r : i8
  }

  tt.func @t7() -> i8 {
    %r = arith.constant 127 : i8
    tt.return %r : i8
  }

  tt.func @t8() -> i8 {
    %r = arith.constant -128 : i8
    tt.return %r : i8
  }
}
