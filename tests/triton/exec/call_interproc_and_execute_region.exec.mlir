// Upstream Triton executable test: python/test/unit/language/test_core.py (test_call)
// Verifies nested tt.call helpers and scf.execute_region across veriton-exec and veriton-eval.
// TEST-ARGS: --arg=0=7 --arg=1=3
// CHECK: Status: UB-free
// CHECK: ret_0 = #x0000001f
module {
  tt.func private @leaf(%x: i32) -> i32 {
    %c1 = arith.constant 1 : i32
    %r = arith.addi %x, %c1 : i32
    tt.return %r : i32
  }

  tt.func private @mid(%a: i32, %b: i32) -> i32 {
    %l = tt.call @leaf(%a) : (i32) -> i32
    %p = arith.muli %l, %b : i32
    tt.return %p : i32
  }

  tt.func public @caller_chain(%a: i32, %b: i32) -> i32 {
    %m = tt.call @mid(%a, %b) : (i32, i32) -> i32
    %r = scf.execute_region -> i32 {
      %s = arith.addi %m, %a : i32
      scf.yield %s : i32
    }
    tt.return %r : i32
  }
}
