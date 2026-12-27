// math.floor and math.ceil disagree on non-integer floats.
// ERROR: Value mismatch
// EXPECT-EVAL: CONFIRMED_VAL
module {
  tt.func public @src(%x: f16) -> f16 {
    %r = math.floor %x : f16
    tt.return %r : f16
  }
  tt.func public @tgt(%x: f16) -> f16 {
    %r = math.ceil %x : f16
    tt.return %r : f16
  }
}
