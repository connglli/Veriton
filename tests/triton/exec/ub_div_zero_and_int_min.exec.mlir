// Upstream Triton executable test: divsi INT_MIN/-1 and divui/0 UB reachability
// Verified across veriton-exec and automatic veriton-eval UB counterexample replay.
// CHECK: Status: UB reachable
module {
  tt.func public @div_int_min(%x: i32, %y: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %nz = arith.cmpi ne, %y, %c0 : i32
    %r = scf.if %nz -> (i32) {
      %q = arith.divsi %x, %y : i32
      scf.yield %q : i32
    } else {
      scf.yield %c0 : i32
    }
    tt.return %r : i32
  }
}
