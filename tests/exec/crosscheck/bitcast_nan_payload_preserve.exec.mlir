// Cross-check NaN payload bit preservation across i32 -> f32 -> i32 bitcast.
// TEST-ARGS: --arg=0=2141192195 --check-ub --check-poison
// CHECK: Status: UB-free
// CHECK: ret_0 = #x7fa00003
// CHECK: Return poison: unreachable
module {
  tt.func public @nan_roundtrip(%x: i32) -> i32 {
    %f = arith.bitcast %x : i32 to f32
    %y = arith.bitcast %f : f32 to i32
    tt.return %y : i32
  }
}
