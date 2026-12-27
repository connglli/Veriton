// Ported from Alive2: alive-tv/bugs/pr45152.srctgt.ll
module {
  tt.func public @src(%c: i1, %p: !tt.ptr<f64>, %Q: !tt.ptr<f64>) -> f64 {
    %c0 = arith.constant 0 : i64
    cf.cond_br %c, ^if, ^end(%c0 : i64)
  ^if:
    %q64 = tt.bitcast %Q : !tt.ptr<f64> -> !tt.ptr<i64>
    %ld = tt.load %q64 : !tt.ptr<i64>
    cf.br ^end(%ld : i64)
  ^end(%phi: i64):
    %p64 = tt.bitcast %p : !tt.ptr<f64> -> !tt.ptr<i64>
    tt.store %p64, %phi : !tt.ptr<i64>
    %cast = arith.bitcast %phi : i64 to f64
    tt.return %cast : f64
  }
  tt.func public @tgt(%c: i1, %p: !tt.ptr<f64>, %Q: !tt.ptr<f64>) -> f64 {
    %z = arith.constant 0.0 : f64
    cf.cond_br %c, ^if, ^end(%z : f64)
  ^if:
    %ld = tt.load %Q : !tt.ptr<f64>
    cf.br ^end(%ld : f64)
  ^end(%phi: f64):
    tt.store %p, %phi : !tt.ptr<f64>
    tt.return %phi : f64
  }
}
