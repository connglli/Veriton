// Verify UB before a loop exceeding --unroll is not masked by !hitUnrollBound
// in either veriton-tv or veriton-exec.
// RUN: bash -c 'out=$(%veriton-tv --unroll=4 %s); rc=$?; test "$rc" -eq 1 && echo "$out" | grep -q "target triggered UB"'
// RUN: bash -c 'out=$(%veriton-exec --unroll=4 --func=tgt %s); rc=$?; test "$rc" -eq 1 && echo "$out" | grep -q "Always UB"'
module {
  tt.func @src(%x: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    tt.return %c0 : i32
  }
  tt.func @tgt(%x: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c10 = arith.constant 10 : i32
    %bad = arith.divsi %x, %c0 : i32
    %acc = scf.for %i = %c0 to %c10 step %c1 iter_args(%a = %c0) -> (i32) : i32 {
      %n = arith.addi %a, %c1 : i32
      scf.yield %n : i32
    }
    tt.return %c0 : i32
  }
}
