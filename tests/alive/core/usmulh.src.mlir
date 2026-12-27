// Ported from Alive2: alive-tv/usmulh.srctgt.ll
// TEST-ARGS: --allow-poison-input
module {
  tt.func public @umulh_ashr(%a: i8, %b: i8) -> i16 {
    %ea = arith.extui %a : i8 to i16
    %eb = arith.extui %b : i8 to i16
    %mul = arith.muli %ea, %eb : i16
    %c8 = arith.constant 8 : i16
    %shr = arith.shrsi %mul, %c8 : i16
    tt.return %shr : i16
  }
  tt.func public @umulh_lshr(%a: i8, %b: i8) -> i16 {
    %ea = arith.extui %a : i8 to i16
    %eb = arith.extui %b : i8 to i16
    %mul = arith.muli %ea, %eb : i16
    %c8 = arith.constant 8 : i16
    %shr = arith.shrui %mul, %c8 : i16
    tt.return %shr : i16
  }
}
