// Ported from Alive2: unit/usmulh.opt (unsigned high multiply via tt.mulhiui)
module {
  tt.func @umulh_1_2() -> i8 {
    %a = arith.constant 1 : i8
    %b = arith.constant 2 : i8
    %r = tt.mulhiui %a, %b : i8
    tt.return %r : i8
  }

  tt.func @umulh_16_16() -> i8 {
    %a = arith.constant 16 : i8
    %b = arith.constant 16 : i8
    %r = tt.mulhiui %a, %b : i8
    tt.return %r : i8
  }

  tt.func @umulh_255_255() -> i8 {
    %a = arith.constant -1 : i8
    %b = arith.constant -1 : i8
    %r = tt.mulhiui %a, %b : i8
    tt.return %r : i8
  }

  tt.func @umulh_comm(%x: i8, %y: i8) -> i8 {
    %r = tt.mulhiui %x, %y : i8
    tt.return %r : i8
  }
}
