// Ported from Alive2: unit/fabs/fmf.opt
module {
  tt.func @src() -> f32 {
    %z = arith.constant 0.0 : f32
    %nz = arith.constant -0.0 : f32
    %negnan = arith.divf %z, %nz : f32
    %r = math.absf %negnan fastmath<nnan> : f32
    tt.return %r : f32
  }
  tt.func @tgt() -> f32 {
    %r = arith.constant 0.0 : f32
    tt.return %r : f32
  }
}
