// Ported from Alive2: alive-tv/attrs/noundef-intrinsic-argument.srctgt.ll
// TEST-ARGS: --allow-poison-input
// math.absf of a noundef argument produces a noundef result.
module {
  tt.func public @src(%a: f32) -> f32 {
    %ai = tt.bitcast %a : f32 -> i32
    %nd = arith.cmpi eq, %ai, %ai : i32
    llvm.intr.assume %nd : i1
    %fabs = math.absf %a : f32
    tt.return %fabs : f32
  }
  tt.func public @tgt(%a: f32) -> f32 {
    %ai = tt.bitcast %a : f32 -> i32
    %nd = arith.cmpi eq, %ai, %ai : i32
    llvm.intr.assume %nd : i1
    %fabs = math.absf %a : f32
    %fi = tt.bitcast %fabs : f32 -> i32
    %nd_ret = arith.cmpi eq, %fi, %fi : i32
    llvm.intr.assume %nd_ret : i1
    tt.return %fabs : f32
  }
}
