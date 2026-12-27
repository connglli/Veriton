// RUN: not %veriton-exec --check-ub %s | grep -q "Status: UB reachable"
// RUN: %veriton-exec --arg=0=1 --check-ub %s | grep -q "Status: UB-free"
module {
  tt.func public @check_assert(%c: i1) -> i32 {
    tt.assert %c, "must be true" : i1
    %z = arith.constant 0 : i32
    tt.return %z : i32
  }
}
