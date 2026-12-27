// Cross-check veriton-exec (Z3) and veriton-eval (zero-Z3) on tt.clmul,
// tt.annotate, tt.call, and scf.execute_region.
// TEST-ARGS: --arg 0=0x13 --arg 1=0x5 --arg 2=1
// CHECK: Status: UB-free (defined executions exist)
// CHECK: Return poison: unreachable
module {
  tt.func private @mix(%a: i32, %b: i32) -> i32 {
    %p = tt.clmul %a, %b : i32
    %q = tt.annotate %p : i32
    tt.return %q : i32
  }

  tt.func @test_ops(%x: i32, %y: i32, %c: i1) -> i32 {
    %m = tt.call @mix(%x, %y) : (i32, i32) -> i32
    %r = scf.execute_region -> i32 {
      cf.cond_br %c, ^bb1, ^bb2
    ^bb1:
      %t = arith.xori %m, %x : i32
      scf.yield %t : i32
    ^bb2:
      %f = arith.xori %m, %y : i32
      scf.yield %f : i32
    }
    tt.return %r : i32
  }
}
