// Paired target for usmulh.src.mlir
module {
  tt.func @umulh_1_2() -> i8 {
    %r = arith.constant 0 : i8
    tt.return %r : i8
  }

  tt.func @umulh_16_16() -> i8 {
    %r = arith.constant 1 : i8
    tt.return %r : i8
  }

  tt.func @umulh_255_255() -> i8 {
    %r = arith.constant -2 : i8
    tt.return %r : i8
  }

  tt.func @umulh_comm(%x: i8, %y: i8) -> i8 {
    %r = tt.mulhiui %y, %x : i8
    tt.return %r : i8
  }
}
