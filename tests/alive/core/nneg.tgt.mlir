// Ported from Alive2: alive-tv/nneg.srctgt.ll
module {
  tt.func public @f1(%x: i8) -> i16 {
    %r = arith.extsi %x : i8 to i16
    tt.return %r : i16
  }
  tt.func public @f2(%x: i8) -> f32 {
    %r = arith.sitofp %x : i8 to f32
    tt.return %r : f32
  }
}
