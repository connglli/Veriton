// Sound: arithmetic NaNs canonicalize to standard GPU qNaN across f16, bf16, f64, and f8E5M2.
module {
  tt.func public @src() -> (i16, i16, i64, i8) {
    %z16 = arith.constant 0.0 : f16
    %n16 = arith.divf %z16, %z16 : f16
    %b16 = arith.bitcast %n16 : f16 to i16

    %zbf = arith.constant 0.0 : bf16
    %nbf = arith.divf %zbf, %zbf : bf16
    %bbf = arith.bitcast %nbf : bf16 to i16

    %z64 = arith.constant 0.0 : f64
    %n64 = arith.divf %z64, %z64 : f64
    %b64 = arith.bitcast %n64 : f64 to i64

    %zf8 = arith.constant 0.0 : f8E5M2
    %nf8 = arith.divf %zf8, %zf8 : f8E5M2
    %bf8 = arith.bitcast %nf8 : f8E5M2 to i8

    tt.return %b16, %bbf, %b64, %bf8 : i16, i16, i64, i8
  }
  tt.func public @tgt() -> (i16, i16, i64, i8) {
    %c16 = arith.constant 32256 : i16
    %cbf = arith.constant 32704 : i16
    %c64 = arith.constant 9221120237041090560 : i64
    %cf8 = arith.constant 126 : i8
    tt.return %c16, %cbf, %c64, %cf8 : i16, i16, i64, i8
  }
}
