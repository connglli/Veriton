// Ported from Alive2: alive-tv/cast.src.ll
module {
  tt.func public @f1(%x: f16, %a: !tt.ptr<f16>) -> i16 {
    tt.store %a, %x : !tt.ptr<f16>
    %ai = tt.bitcast %a : !tt.ptr<f16> -> !tt.ptr<i16>
    %i = tt.load %ai : !tt.ptr<i16>
    tt.return %i : i16
  }
}
