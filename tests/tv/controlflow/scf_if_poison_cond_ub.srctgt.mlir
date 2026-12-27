// Branching in scf.if on a poison condition is immediate UB, unlike arith.select.
// TEST-ARGS: --allow-poison-input
// ERROR: Source is more defined than target
// EXPECT-EVAL: CONFIRMED_UB
module {
  tt.func public @src(%c: i1, %a: i32) -> i32 {
    %r = arith.select %c, %a, %a : i32
    tt.return %r : i32
  }
  tt.func public @tgt(%c: i1, %a: i32) -> i32 {
    %r = scf.if %c -> (i32) {
      scf.yield %a : i32
    } else {
      scf.yield %a : i32
    }
    tt.return %r : i32
  }
}
