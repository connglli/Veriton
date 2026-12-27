// Ported from Alive2: alive-exec/br-poison.exec.ll
// TEST-ARGS: --allow-poison-input --check-ub
// CHECK: Status: UB reachable
// CHECK: %arg0 = poison
module {
  tt.func public @main(%c: i1) -> i32 {
    cf.cond_br %c, ^a, ^b
  ^a:
    %c1 = arith.constant 1 : i32
    tt.return %c1 : i32
  ^b:
    %c2 = arith.constant 2 : i32
    tt.return %c2 : i32
  }
}
