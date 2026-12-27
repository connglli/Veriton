// Ported from Alive2: alive-tv/cast.tgt.ll
module {
  tt.func public @f1(%x: f16, %a: !tt.ptr<f16>) -> i16 {
    tt.store %a, %x : !tt.ptr<f16>
    %i = arith.bitcast %x : f16 to i16
    tt.return %i : i16
  }
}
