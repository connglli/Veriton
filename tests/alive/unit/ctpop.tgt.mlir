// Paired target for ctpop.src.mlir
module {
  tt.func @const32() -> i8 {
    %r = arith.constant 1 : i8
    tt.return %r : i8
  }

  tt.func @var_shl() -> i8 {
    %r = arith.constant 5 : i8
    tt.return %r : i8
  }

  tt.func @zero() -> i8 {
    %r = arith.constant 0 : i8
    tt.return %r : i8
  }

  tt.func @all_ones() -> i8 {
    %r = arith.constant 8 : i8
    tt.return %r : i8
  }

  tt.func @icmp_sle(%x: i8) -> i1 {
    %r = arith.constant true
    tt.return %r : i1
  }

  tt.func @icmp_sgt_false(%x: i8) -> i1 {
    %r = arith.constant false
    tt.return %r : i1
  }
}
