// Upstream Triton regression: speculating arith.divsi out of a guarded branch triggers INT_MIN / -1 UB.
// ERROR: Source is more defined than target
module {
  tt.func public @src(%a: i32, %b: i32, %cond: i1) -> i32 {
    %c0 = arith.constant 0 : i32
    %r = scf.if %cond -> (i32) {
      %q = arith.divsi %a, %b : i32
      scf.yield %q : i32
    } else {
      scf.yield %c0 : i32
    }
    tt.return %r : i32
  }

  tt.func public @tgt(%a: i32, %b: i32, %cond: i1) -> i32 {
    %c0 = arith.constant 0 : i32
    %q = arith.divsi %a, %b : i32
    %r = arith.select %cond, %q, %c0 : i32
    tt.return %r : i32
  }
}
