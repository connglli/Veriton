// Ported from Alive2: alive-tv/nneg.srctgt.ll
// TEST-ARGS: --allow-poison-input
module {
  tt.func public @f1(%x: i8) -> i16 {
    %r = arith.extui %x nneg : i8 to i16
    tt.return %r : i16
  }
  tt.func public @f2(%x: i8) -> f32 {
    %r = arith.uitofp %x nneg : i8 to f32
    tt.return %r : f32
  }
}
