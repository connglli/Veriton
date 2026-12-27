// Ported from Alive2: alive-tv/ssub-cmp-zero.v1.srctgt.ll
module {
  tt.func public @f_sge(%x: i8, %y: i8) -> i1 {
    %r = arith.cmpi sge, %x, %y : i8
    tt.return %r : i1
  }
  tt.func public @f_sgt(%x: i8, %y: i8) -> i1 {
    %r = arith.cmpi sgt, %x, %y : i8
    tt.return %r : i1
  }
}
