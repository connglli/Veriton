// Adding nnan flag makes target return poison on NaN input.
// ERROR: Target is more poisonous than source
module {
  tt.func public @src(%x: f16, %y: f16) -> f16 {
    %r = arith.addf %x, %y : f16
    tt.return %r : f16
  }
  tt.func public @tgt(%x: f16, %y: f16) -> f16 {
    %r = arith.addf %x, %y fastmath<nnan> : f16
    tt.return %r : f16
  }
}
