// Sound: minsi(a, maxsi(a, b)) == a and minui(a, maxui(a, b)) == a.
module {
  tt.func public @src(%a: i32, %b: i32) -> (i32, i32) {
    %mx = arith.maxsi %a, %b : i32
    %r1 = arith.minsi %a, %mx : i32
    %mxu = arith.maxui %a, %b : i32
    %r2 = arith.minui %a, %mxu : i32
    tt.return %r1, %r2 : i32, i32
  }
  tt.func public @tgt(%a: i32, %b: i32) -> (i32, i32) {
    tt.return %a, %a : i32, i32
  }
}
