// Upstream Triton executable test: python/test/unit/language/test_core.py (test_nested_if_else_return)
// Verifies 3-level nested scf.if branch dispatch across veriton-exec and veriton-eval.
// TEST-ARGS: --arg=0=1 --arg=1=0 --arg=2=0
// CHECK: Status: UB-free
// CHECK: ret_0 = #x00000003
module {
  tt.func public @nested_if_else(%c1: i1, %c2: i1, %c3: i1) -> i32 {
    %k1 = arith.constant 1 : i32
    %k2 = arith.constant 2 : i32
    %k3 = arith.constant 3 : i32
    %k4 = arith.constant 4 : i32
    %r = scf.if %c1 -> (i32) {
      %r1 = scf.if %c2 -> (i32) {
        scf.yield %k1 : i32
      } else {
        %r2 = scf.if %c3 -> (i32) {
          scf.yield %k2 : i32
        } else {
          scf.yield %k3 : i32
        }
        scf.yield %r2 : i32
      }
      scf.yield %r1 : i32
    } else {
      scf.yield %k4 : i32
    }
    tt.return %r : i32
  }
}
