// Regression test: veriton-tv binary itself MUST NOT parse // TEST-ARGS: banner comments!
// With default --allow-poison-input=false, %x == %x is always true so src == tgt.
// With --allow-poison-input=true on CLI, poison %x makes scf.if branch on poison (UB in tgt).
// RUN: %veriton-tv %s | grep -q "Transformation seems to be correct!"
// RUN: not %veriton-tv --allow-poison-input %s | grep -q "Transformation doesn't verify!"
// TEST-ARGS: --allow-poison-input
module {
  tt.func public @src(%x: i32) -> i32 {
    tt.return %x : i32
  }
  tt.func public @tgt(%x: i32) -> i32 {
    %c = arith.cmpi eq, %x, %x : i32
    %r = scf.if %c -> (i32) {
      scf.yield %x : i32
    } else {
      %z = arith.constant 0 : i32
      scf.yield %z : i32
    }
    tt.return %r : i32
  }
}
