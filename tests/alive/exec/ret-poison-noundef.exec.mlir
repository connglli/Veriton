// Ported from Alive2: alive-exec/ret-poison-noundef.exec.ll
// TEST-ARGS: --check-poison
// CHECK: Status: UB-free
// CHECK: Return poison: reachable
// CHECK: ret_0 = poison
module {
  tt.func public @main() -> i32 {
    %p = ub.poison : i32
    tt.return %p : i32
  }
}
