// Cross-check veriton-exec and veriton-eval on extui nneg and uitofp nneg poison.
// TEST-ARGS: --check-poison
// CHECK: Status: UB-free
// CHECK: Return poison: reachable
module {
  tt.func public @extui_nneg(%x: i8) -> i16 {
    %r = arith.extui %x nneg : i8 to i16
    tt.return %r : i16
  }
  tt.func public @uitofp_nneg(%x: i8) -> f32 {
    %r = arith.uitofp %x nneg : i8 to f32
    tt.return %r : f32
  }
}
