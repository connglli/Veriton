// Adding ninf flag makes target return poison on Inf input/result.
// ERROR: Target is more poisonous than source
module {
  tt.func public @src(%x: f16, %y: f16) -> f16 {
    %r = arith.mulf %x, %y : f16
    tt.return %r : f16
  }
  tt.func public @tgt(%x: f16, %y: f16) -> f16 {
    %r = arith.mulf %x, %y fastmath<ninf> : f16
    tt.return %r : f16
  }
}
