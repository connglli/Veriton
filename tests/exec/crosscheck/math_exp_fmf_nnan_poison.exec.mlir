// Cross-check fastmath<nnan> on math transcendentals (math.exp) in both
// veriton-exec (SMT) and veriton-eval (zero-Z3).
// RUN: %veriton-exec --arg=0=nan %s | grep -q "ret_0 = poison"
// RUN: %veriton-exec --arg=0=nan %s | grep -q "Return poison: reachable"
// RUN: %veriton-eval --eval --arg=0=0x7fc00000 %s | grep -q "Return poison: yes"
// RUN: %veriton-eval --eval --arg=0=1.0 %s | grep -q "Return poison: no"
module {
  tt.func @exp_nnan(%x: f32) -> f32 {
    %e = math.exp %x fastmath<nnan> : f32
    tt.return %e : f32
  }
}
