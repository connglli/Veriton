// Upstream Triton regression: python/test/unit/language/test_random.py (issue #10597, int64)
// Folding negative i64 via (x ^ -1) avoids INT64_MIN overflow; math.absi produces negative float.
// ERROR: Value mismatch
module {
  tt.func public @src(%x: i64) -> f64 {
    %zero = arith.constant 0 : i64
    %neg1 = arith.constant -1 : i64
    %scale = arith.constant 1.0842021724855044E-19 : f64
    %lt = arith.cmpi slt, %x, %zero : i64
    %inv = arith.xori %x, %neg1 : i64
    %folded = arith.select %lt, %inv, %x : i64
    %f = arith.sitofp %folded : i64 to f64
    %out = arith.mulf %f, %scale : f64
    tt.return %out : f64
  }

  tt.func public @tgt(%x: i64) -> f64 {
    %scale = arith.constant 1.0842021724855044E-19 : f64
    %folded = math.absi %x : i64
    %f = arith.sitofp %folded : i64 to f64
    %out = arith.mulf %f, %scale : f64
    tt.return %out : f64
  }
}
