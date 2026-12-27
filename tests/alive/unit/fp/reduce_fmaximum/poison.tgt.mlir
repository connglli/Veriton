// Paired target for poison.src.mlir
module {
  tt.func @poison_all() -> f32 {
    %r = ub.poison : f32
    tt.return %r : f32
  }

  tt.func @poison_lane1(%v0: f32) -> f32 {
    %r = ub.poison : f32
    tt.return %r : f32
  }
}
