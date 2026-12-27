// sitofp vs uitofp differ on negative bit patterns.
// ERROR: Value mismatch
// EXPECT-EVAL: CONFIRMED_VAL
module {
  tt.func public @src(%x: i8) -> f16 {
    %r = arith.sitofp %x : i8 to f16
    tt.return %r : f16
  }
  tt.func public @tgt(%x: i8) -> f16 {
    %r = arith.uitofp %x : i8 to f16
    tt.return %r : f16
  }
}
