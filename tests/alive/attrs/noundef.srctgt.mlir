// Ported from Alive2: alive-tv/attrs/noundef.srctgt.ll
// With Veriton's default --allow-poison-input=false (noundef input), branching on %cond cannot hit poison UB.
module {
  tt.func public @src(%cond: i1) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %r = arith.select %cond, %c0, %c1 : i32
    tt.return %r : i32
  }
  tt.func public @tgt(%cond: i1) -> i32 {
    %r = scf.if %cond -> (i32) {
      %c0 = arith.constant 0 : i32
      scf.yield %c0 : i32
    } else {
      %c1 = arith.constant 1 : i32
      scf.yield %c1 : i32
    }
    tt.return %r : i32
  }
}
