// Upstream Triton regression: python/test/unit/language/test_standard.py (test_argminmax_special_values)
// Bit-comparing floats instead of FP equality breaks tie-breaking between -0.0 and +0.0.
// ERROR: Value mismatch
module {
  tt.func public @src(%a: f32, %b: f32) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %ge = arith.cmpf oge, %a, %b : f32
    %r = arith.select %ge, %c0, %c1 : i32
    tt.return %r : i32
  }

  tt.func public @tgt(%a: f32, %b: f32) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %gt = arith.cmpf ogt, %a, %b : f32
    %ai = arith.bitcast %a : f32 to i32
    %bi = arith.bitcast %b : f32 to i32
    %beq = arith.cmpi eq, %ai, %bi : i32
    %pick = arith.ori %gt, %beq : i1
    %r = arith.select %pick, %c0, %c1 : i32
    tt.return %r : i32
  }
}
