// Paired target for expand.src.mlir
module {
  tt.func @t0(%a: i8) -> i8 {
    %c0 = arith.constant 0 : i8
    %is_neg = arith.cmpi slt, %a, %c0 : i8
    %neg = arith.subi %c0, %a : i8
    %r = arith.select %is_neg, %neg, %a : i8
    tt.return %r : i8
  }
}
