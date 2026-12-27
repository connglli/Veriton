// Paired target for fcmp.src.mlir
module {
  tt.func @t0() -> i1 {
    %r = arith.constant false
    tt.return %r : i1
  }

  tt.func @t1() -> i1 {
    %r = arith.constant true
    tt.return %r : i1
  }

  tt.func @t2() -> i1 {
    %r = arith.constant true
    tt.return %r : i1
  }

  tt.func @t3() -> i1 {
    %r = arith.constant false
    tt.return %r : i1
  }

  tt.func @t4() -> i1 {
    %r = arith.constant true
    tt.return %r : i1
  }

  tt.func @t5() -> i1 {
    %r = arith.constant false
    tt.return %r : i1
  }

  tt.func @t6() -> i1 {
    %r = arith.constant true
    tt.return %r : i1
  }

  tt.func @t7() -> i1 {
    %r = arith.constant true
    tt.return %r : i1
  }

  tt.func @t8() -> i1 {
    %r = arith.constant true
    tt.return %r : i1
  }

  tt.func @t9() -> i1 {
    %r = arith.constant false
    tt.return %r : i1
  }
}
