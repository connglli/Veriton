// Ported from Alive2: alive-exec/br-poison.exec.ll
// CHECK: Status: Always UB
// CHECK-NOT: Sample defined execution
module {
  tt.func public @main() -> i32 {
    %p = ub.poison : i1
    cf.cond_br %p, ^a, ^b
  ^a:
    %c1 = arith.constant 1 : i32
    tt.return %c1 : i32
  ^b:
    %c2 = arith.constant 2 : i32
    tt.return %c2 : i32
  }
}
