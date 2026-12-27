// Distinct transcendentals (exp vs log) are distinct UFs and do not verify equal.
// ERROR: Value mismatch
// EXPECT-EVAL: CONFIRMED_VAL
module {
  tt.func public @src(%x: f32) -> f32 {
    %r = math.exp %x : f32
    tt.return %r : f32
  }
  tt.func public @tgt(%x: f32) -> f32 {
    %r = math.log %x : f32
    tt.return %r : f32
  }
}
