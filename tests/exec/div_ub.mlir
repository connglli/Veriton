// RUN: not %veriton-exec --check-ub %s | grep -q "Status: UB reachable"
// RUN: %veriton-exec --arg=0=10 --arg=1=2 --check-ub %s | grep -q "Status: UB-free"
module {
  tt.func public @div_ub(%a: i32, %b: i32) -> i32 {
    %q = arith.divsi %a, %b : i32
    tt.return %q : i32
  }
}
