// Ported from Alive2: alive-tv/usmulh.srctgt.ll
module {
  tt.func public @umulh_ashr(%a: i8, %b: i8) -> i16 {
    %res = tt.mulhiui %a, %b : i8
    %ext = arith.extsi %res : i8 to i16
    tt.return %ext : i16
  }
  tt.func public @umulh_lshr(%a: i8, %b: i8) -> i16 {
    %res = tt.mulhiui %a, %b : i8
    %ext = arith.extui %res : i8 to i16
    tt.return %ext : i16
  }
}
