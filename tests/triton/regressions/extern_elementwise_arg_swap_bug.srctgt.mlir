// Upstream Triton regression: pure tt.extern_elementwise is not assumed commutative in SMT.
// Swapping operands of an arbitrary pure external function (e.g. atan2/pow) is unsound.
// ERROR: Value mismatch
module {
  tt.func public @src(%a: f32, %b: f32) -> f32 {
    %r = tt.extern_elementwise %a, %b {libname = "", libpath = "", pure = true, symbol = "__nv_atan2f"} : (f32, f32) -> f32
    tt.return %r : f32
  }

  tt.func public @tgt(%a: f32, %b: f32) -> f32 {
    %r = tt.extern_elementwise %b, %a {libname = "", libpath = "", pure = true, symbol = "__nv_atan2f"} : (f32, f32) -> f32
    tt.return %r : f32
  }
}
