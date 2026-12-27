// Ported from Alive2: alive-tv/attrs/init-bb.srctgt.ll
// ERROR: Value mismatch
// Even with num in [0, 8), half(7) / 10.0 != half(7) * (1.0 / 10.0) by 1 ULP in IEEE f16.
module {
  tt.func public @src(%num: i8) -> f16 {
    %c8 = arith.constant 8 : i8
    %in = arith.cmpi ult, %num, %c8 : i8
    llvm.intr.assume %in : i1
    %conv1 = arith.uitofp %num : i8 to f16
    %c10 = arith.constant 10.0 : f16
    %div = arith.divf %conv1, %c10 : f16
    tt.return %div : f16
  }
  tt.func public @tgt(%num: i8) -> f16 {
    %conv1 = arith.uitofp %num : i8 to f16
    %c1 = arith.constant 1.0 : f16
    %c10 = arith.constant 10.0 : f16
    %inv = arith.divf %c1, %c10 : f16
    %mul = arith.mulf %conv1, %inv : f16
    tt.return %mul : f16
  }
}
