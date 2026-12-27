// Ported from Alive2: alive-tv/fp/nondet-model.srctgt.ll
// TEST-ARGS: --allow-poison-input
// ERROR: Value mismatch
module {
  tt.func public @src(%x: i1, %y: f16) -> f16 {
    %z = arith.uitofp %x : i1 to f16
    %m = arith.mulf %y, %z fastmath<nsz> : f16
    tt.return %m : f16
  }
  tt.func public @tgt(%x: i1, %y: f16) -> f16 {
    %c0 = arith.constant 0.000000e+00 : f16
    %m = arith.select %x, %y, %c0 : f16
    tt.return %m : f16
  }
}
