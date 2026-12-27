// Ported from Alive2: unit/fp/fma-poison-error.opt
// TEST-ARGS: --allow-poison-input
// ERROR: Target is more poisonous than source
module {
  tt.func @src(%a: f32, %b: f32, %c: f32) -> f32 {
    %t = math.fma %a, %b, %c : f32
    tt.return %t : f32
  }
  tt.func @tgt(%a: f32, %b: f32, %c: f32) -> f32 {
    %t = ub.poison : f32
    tt.return %t : f32
  }
}
