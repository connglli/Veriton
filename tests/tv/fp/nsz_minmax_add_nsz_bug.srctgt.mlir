// Adding fastmath<nsz> to minimumf(%x, 1.0) is unsound: when %x = -0.0,
// src strictly returns -0.0 while tgt may return +0.0.
// RUN: bash -c 'out=$(%veriton-tv %s); rc=$?; test "$rc" -eq 1 && echo "$out" | grep -q "Transformation doesn'\''t verify!"'
// RUN: bash -c 'out=$(%veriton-tv --concrete-precheck %s); rc=$?; test "$rc" -eq 1 && echo "$out" | grep -q "Transformation doesn'\''t verify!"'
module {
  tt.func public @src(%x: f32) -> f32 {
    %one = arith.constant 1.0 : f32
    %r = arith.minimumf %x, %one : f32
    tt.return %r : f32
  }
  tt.func public @tgt(%x: f32) -> f32 {
    %one = arith.constant 1.0 : f32
    %r = arith.minimumf %x, %one fastmath<nsz> : f32
    tt.return %r : f32
  }
}
