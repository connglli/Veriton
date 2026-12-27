// Ported from Alive2: alive-tv/fp/fptoui-rtz.srctgt.ll
// TEST-ARGS: --check-ub --check-poison
// CHECK: Status: UB-free
// CHECK: ret_0 = #x0000001f
// CHECK: Return poison: unreachable
module {
  tt.func public @main() -> i32 {
    %c = arith.constant 3.150000e+01 : f32
    %v = arith.fptoui %c : f32 to i32
    tt.return %v : i32
  }
}
