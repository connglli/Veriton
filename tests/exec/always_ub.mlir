// RUN: not %veriton-exec %s | grep -q "Status: Always UB"
module {
  tt.func public @always_ub(%x: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %q = arith.divsi %x, %c0 : i32
    tt.return %q : i32
  }
}
