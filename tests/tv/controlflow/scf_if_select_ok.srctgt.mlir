// Sound: pure scf.if matches arith.select when condition is non-poison.
module {
  tt.func public @src(%c: i1, %a: i32, %b: i32) -> i32 {
    %r = scf.if %c -> (i32) {
      scf.yield %a : i32
    } else {
      scf.yield %b : i32
    }
    tt.return %r : i32
  }
  tt.func public @tgt(%c: i1, %a: i32, %b: i32) -> i32 {
    %r = arith.select %c, %a, %b : i32
    tt.return %r : i32
  }
}
