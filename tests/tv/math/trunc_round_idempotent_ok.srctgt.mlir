// Sound: trunc(trunc(x)) == trunc(x) and roundeven(roundeven(x)) == roundeven(x).
module {
  tt.func public @src(%x: f16) -> (f16, f16) {
    %t1 = math.trunc %x : f16
    %t2 = math.trunc %t1 : f16
    %r1 = math.roundeven %x : f16
    %r2 = math.roundeven %r1 : f16
    tt.return %t2, %r2 : f16, f16
  }
  tt.func public @tgt(%x: f16) -> (f16, f16) {
    %t = math.trunc %x : f16
    %r = math.roundeven %x : f16
    tt.return %t, %r : f16, f16
  }
}
