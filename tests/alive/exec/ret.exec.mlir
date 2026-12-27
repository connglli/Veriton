// Ported from Alive2: alive-exec/ret.exec.ll
// TEST-ARGS: --check-ub --check-poison
// CHECK: Status: UB-free
// CHECK: ret_0 = #x00000003
// CHECK: Return poison: unreachable
module {
  tt.func public @main() -> i32 {
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %a = arith.addi %c1, %c2 : i32
    tt.return %a : i32
  }
}
