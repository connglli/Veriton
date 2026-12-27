// Sound: cf.cond_br diamond with block args equals arith.select.
module {
  tt.func public @src(%c: i1, %a: i32, %b: i32) -> i32 {
    cf.cond_br %c, ^bb1(%a : i32), ^bb1(%b : i32)
  ^bb1(%v: i32):
    tt.return %v : i32
  }
  tt.func public @tgt(%c: i1, %a: i32, %b: i32) -> i32 {
    %r = arith.select %c, %a, %b : i32
    tt.return %r : i32
  }
}
