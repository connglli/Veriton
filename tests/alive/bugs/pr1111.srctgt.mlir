// Ported from Alive2: alive-tv/bugs/pr1111.srctgt.ll
// ERROR: Value mismatch
module {
  tt.func public @src(%X: f64) -> i1 {
    %tmp = arith.cmpf une, %X, %X : f64
    tt.return %tmp : i1
  }
  tt.func public @tgt(%X: f64) -> i1 {
    %f = arith.constant false
    tt.return %f : i1
  }
}
