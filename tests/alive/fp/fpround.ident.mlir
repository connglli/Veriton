// Ported from Alive2: alive-tv/fp/fpround.ident.ll
module {
  tt.func public @src() -> (f32, f32, f32, f32, f32, f32, f32, f32, f32, f32) {
    %p = arith.constant 5.000000e-01 : f32
    %m = arith.constant -5.000000e-01 : f32
    %a = math.ceil %p : f32
    %b = math.ceil %m : f32
    %c = math.floor %p : f32
    %d = math.floor %m : f32
    %e = math.round %p : f32
    %f = math.round %m : f32
    %g = math.trunc %p : f32
    %h = math.trunc %m : f32
    %i = math.roundeven %p : f32
    %j = math.roundeven %m : f32
    tt.return %a, %b, %c, %d, %e, %f, %g, %h, %i, %j : f32, f32, f32, f32, f32, f32, f32, f32, f32, f32
  }
}
