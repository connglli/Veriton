// Sound: tests UF solver UNSAT under conditional control flow AND exact IEEE fallback when UF is SAT.
module {
  tt.func public @src(%a: f32, %b: f32, %c: i1) -> (f32, f32) {
    %one = arith.constant 1.0 : f32
    %r1 = scf.if %c -> (f32) {
      %s = arith.addf %a, %b : f32
      %q = math.sqrt %s : f32
      scf.yield %q : f32
    } else {
      %d = arith.divf %a, %b : f32
      scf.yield %d : f32
    }
    %r2 = arith.mulf %a, %one : f32
    tt.return %r1, %r2 : f32, f32
  }
  tt.func public @tgt(%a: f32, %b: f32, %c: i1) -> (f32, f32) {
    %r1 = scf.if %c -> (f32) {
      %s = arith.addf %b, %a : f32
      %q = math.sqrt %s : f32
      scf.yield %q : f32
    } else {
      %d = arith.divf %a, %b : f32
      scf.yield %d : f32
    }
    tt.return %r1, %a : f32, f32
  }
}
