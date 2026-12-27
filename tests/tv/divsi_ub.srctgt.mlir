// Speculatively hoisting arith.divsi out of scf.if introduces UB on %b == 0.
// ERROR: Source is more defined than target
// EXPECT-EVAL: CONFIRMED_UB
module {
  tt.func public @src(%a: i32, %b: i32, %c: i1) -> i32 {
    %c0 = arith.constant 0 : i32
    %r = scf.if %c -> (i32) {
      %q = arith.divsi %a, %b : i32
      scf.yield %q : i32
    } else {
      scf.yield %c0 : i32
    }
    tt.return %r : i32
  }
  tt.func public @tgt(%a: i32, %b: i32, %c: i1) -> i32 {
    %c0 = arith.constant 0 : i32
    %q = arith.divsi %a, %b : i32
    %r = arith.select %c, %q, %c0 : i32
    tt.return %r : i32
  }
}
