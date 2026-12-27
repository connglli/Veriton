// Ported from Alive2: alive-tv/ssub-cmp-zero.v0.srctgt.ll
module {
  tt.func public @f_eq(%x: i8, %y: i8) -> i1 {
    %r = arith.cmpi eq, %x, %y : i8
    tt.return %r : i1
  }
  tt.func public @f_ne(%x: i8, %y: i8) -> i1 {
    %r = arith.cmpi ne, %x, %y : i8
    tt.return %r : i1
  }
  tt.func public @f_sle(%x: i8, %y: i8) -> i1 {
    %r = arith.cmpi sle, %x, %y : i8
    tt.return %r : i1
  }
  tt.func public @f_slt(%x: i8, %y: i8) -> i1 {
    %r = arith.cmpi slt, %x, %y : i8
    tt.return %r : i1
  }
}
