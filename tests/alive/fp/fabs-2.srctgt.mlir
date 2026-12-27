// Ported from Alive2: alive-tv/fp/fabs-2.srctgt.ll
// ERROR: Value mismatch
module {
  tt.func public @src() -> (f32, f32, f32, f32, f32, f32, f32, f32) {
    %p1 = arith.constant 1.000000e+00 : f32
    %m1 = arith.constant -1.000000e+00 : f32
    %p0 = arith.constant 0.000000e+00 : f32
    %m0 = arith.constant -0.000000e+00 : f32
    %one = arith.divf %p1, %p1 : f32
    %minusone = arith.divf %p1, %m1 : f32
    %zero = arith.divf %p0, %p1 : f32
    %minuszero = arith.divf %p0, %m1 : f32
    %inf = arith.divf %p1, %p0 : f32
    %neginf = arith.divf %p1, %m0 : f32
    %nan = arith.divf %p0, %p0 : f32
    %negnan = arith.divf %p0, %m0 : f32

    %f1 = math.absf %one : f32
    %f2 = math.absf %minusone : f32
    %f3 = math.absf %zero : f32
    %f4 = math.absf %minuszero : f32
    %f5 = math.absf %inf : f32
    %f6 = math.absf %neginf : f32
    %f7 = math.absf %nan : f32
    %f8 = math.absf %negnan : f32

    tt.return %f1, %f2, %f3, %f4, %f5, %f6, %f7, %f8 : f32, f32, f32, f32, f32, f32, f32, f32
  }
  tt.func public @tgt() -> (f32, f32, f32, f32, f32, f32, f32, f32) {
    %p1 = arith.constant 1.000000e+00 : f32
    %m1 = arith.constant -1.000000e+00 : f32
    %p0 = arith.constant 0.000000e+00 : f32
    %m0 = arith.constant -0.000000e+00 : f32
    %minusone = arith.divf %p1, %m1 : f32
    %minuszero = arith.divf %p0, %m1 : f32
    %minusinf = arith.divf %p1, %m0 : f32
    %minusnan = arith.divf %p0, %m0 : f32

    tt.return %minusone, %minusone, %minuszero, %minuszero, %minusinf, %minusinf, %minusnan, %minusnan : f32, f32, f32, f32, f32, f32, f32, f32
  }
}
