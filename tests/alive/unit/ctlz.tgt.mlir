// Paired target for ctlz.src.mlir
module {
  tt.func @const32() -> i8 {
    %r = arith.constant 2 : i8
    tt.return %r : i8
  }

  tt.func @const0() -> i8 {
    %r = arith.constant 8 : i8
    tt.return %r : i8
  }

  tt.func @var_shl() -> i8 {
    %r = arith.constant 4 : i8
    tt.return %r : i8
  }

  tt.func @var_shr() -> i8 {
    %r = arith.constant 3 : i8
    tt.return %r : i8
  }

  tt.func @zero_i4() -> i4 {
    %r = arith.constant 0 : i4
    tt.return %r : i4
  }

  tt.func @sge_1(%x: i4) -> i1 {
    %r = arith.constant true
    tt.return %r : i1
  }

  tt.func @sge_3(%x: i8) -> i1 {
    %r = arith.constant true
    tt.return %r : i1
  }
}
