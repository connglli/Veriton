// Inverted cf.cond_br targets produce wrong value.
// ERROR: Value mismatch
// EXPECT-EVAL: CONFIRMED_VAL
module {
  tt.func public @src(%c: i1, %a: i32, %b: i32) -> i32 {
    cf.cond_br %c, ^bb1(%a : i32), ^bb1(%b : i32)
  ^bb1(%v: i32):
    tt.return %v : i32
  }
  tt.func public @tgt(%c: i1, %a: i32, %b: i32) -> i32 {
    cf.cond_br %c, ^bb1(%b : i32), ^bb1(%a : i32)
  ^bb1(%v: i32):
    tt.return %v : i32
  }
}
