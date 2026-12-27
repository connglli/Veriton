// RUN: %veriton-exec --check-ub %s | grep -q "Status: UB-free"
// RUN: not %veriton-exec --allow-poison-input --check-ub %s | grep -q "Status: UB reachable"
module {
  tt.func public @branch_on_arg(%c: i1) -> i32 {
    %r = scf.if %c -> (i32) {
      %c1 = arith.constant 1 : i32
      scf.yield %c1 : i32
    } else {
      %c0 = arith.constant 0 : i32
      scf.yield %c0 : i32
    }
    tt.return %r : i32
  }
}
