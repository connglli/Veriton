// Verify UF FP fast path proves heavy IEEE-754 f64 global-memory stores
// without bit-blasting (Check 3 memory_uf_fastpath).
// RUN: %veriton-tv --smt-stats %s | grep -q "uf_fastpath=1"
// RUN: %veriton-tv %s | grep -q "Transformation seems to be correct!"
module {
  tt.func @src(%p: !tt.ptr<f64>, %a: f64, %b: f64, %c: f64) {
    %s1 = arith.addf %a, %b : f64
    %m1 = arith.mulf %s1, %c : f64
    tt.store %p, %m1 : !tt.ptr<f64>
    tt.return
  }

  tt.func @tgt(%p: !tt.ptr<f64>, %a: f64, %b: f64, %c: f64) {
    %s1 = arith.addf %b, %a : f64
    %m1 = arith.mulf %c, %s1 : f64
    tt.store %p, %m1 : !tt.ptr<f64>
    tt.return
  }
}
