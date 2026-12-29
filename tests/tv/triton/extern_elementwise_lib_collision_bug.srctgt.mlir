// Verify tt.extern_elementwise includes libname and libpath in its UF key and
// never collides with math.* uninterpreted functions.
// RUN: bash -c 'out=$(%veriton-tv %s); rc=$?; test "$rc" -eq 1 && echo "$out" | grep -q "Transformation doesn'\''t verify!"'
// RUN: bash -c 'out=$(%veriton-tv --concrete-precheck %s); rc=$?; test "$rc" -eq 1 && echo "$out" | grep -q "Transformation doesn'\''t verify!"'
module {
  tt.func public @src(%x: f32) -> (f32, f32) {
    %r0 = tt.extern_elementwise %x {libname = "libA", libpath = "/a.bc", pure = true, symbol = "foo"} : (f32) -> f32
    %r1 = math.exp %x : f32
    tt.return %r0, %r1 : f32, f32
  }

  tt.func public @tgt(%x: f32) -> (f32, f32) {
    %r0 = tt.extern_elementwise %x {libname = "libB", libpath = "/b.bc", pure = true, symbol = "foo"} : (f32) -> f32
    %r1 = tt.extern_elementwise %x {libname = "evil", libpath = "/evil.bc", pure = true, symbol = "math.exp"} : (f32) -> f32
    tt.return %r0, %r1 : f32, f32
  }
}
