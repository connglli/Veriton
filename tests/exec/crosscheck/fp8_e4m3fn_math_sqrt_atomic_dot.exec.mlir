// Verify f8E4M3FN support without Z3 crashes in math.exp (with fastmath),
// tt.precise_sqrt, tt.atomic_rmw fadd, tt.dot with f8E4M3FN accumulator, and
// f32 tt.atomic_rmw max in both SMT and Eval.
// RUN: %veriton-exec --func=fp8_math_sqrt --arg=0=0x38 %s | grep -q "Status: UB-free"
// RUN: %veriton-eval --eval --func=fp8_math_sqrt --arg=0=0x38 %s | grep -q "Outcome: OK"
// RUN: %veriton-exec --func=fp8_atomic_fadd --arg=1=0x38 %s | grep -q "Sample defined execution:"
// RUN: %veriton-eval --eval --func=fp8_atomic_fadd --arg=1=0x38 %s | grep -q "Outcome: OK"
// RUN: %veriton-exec --func=f32_atomic_max --arg=1=-1.0 %s | grep -q "Sample defined execution:"
// RUN: %veriton-eval --eval --func=f32_atomic_max --arg=1=-1.0 %s | grep -q "Outcome: OK"
// RUN: %veriton-exec --func=fp8_dot_acc %s | grep -q "Status: UB-free"
// RUN: %veriton-eval --eval --func=fp8_dot_acc %s | grep -q "Outcome: OK"
// RUN: %veriton-tv %s | grep -q "Transformation seems to be correct!"
module {
  tt.func @fp8_math_sqrt(%x: f8E4M3FN) -> (f8E4M3FN, f8E4M3FN) {
    %e = math.exp %x fastmath<nnan,nsz> : f8E4M3FN
    %s = tt.precise_sqrt %x : f8E4M3FN
    tt.return %e, %s : f8E4M3FN, f8E4M3FN
  }
  tt.func @fp8_atomic_fadd(%p: !tt.ptr<f8E4M3FN>, %v: f8E4M3FN) -> f8E4M3FN {
    %r = tt.atomic_rmw fadd, relaxed, gpu, %p, %v : (!tt.ptr<f8E4M3FN>, f8E4M3FN) -> f8E4M3FN
    tt.return %r : f8E4M3FN
  }
  tt.func @f32_atomic_max(%p: !tt.ptr<f32>, %v: f32) -> f32 {
    %r = tt.atomic_rmw max, relaxed, gpu, %p, %v : (!tt.ptr<f32>, f32) -> f32
    tt.return %r : f32
  }
  tt.func @fp8_dot_acc() -> tensor<16x16xf8E4M3FN> {
    %a = arith.constant dense<1.0> : tensor<16x16xf8E4M3FN>
    %b = arith.constant dense<1.0> : tensor<16x16xf8E4M3FN>
    %c = arith.constant dense<0.0> : tensor<16x16xf8E4M3FN>
    %r = tt.dot %a, %b, %c, inputPrecision = ieee : tensor<16x16xf8E4M3FN> * tensor<16x16xf8E4M3FN> -> tensor<16x16xf8E4M3FN>
    tt.return %r : tensor<16x16xf8E4M3FN>
  }
  tt.func @src() -> f8E4M3FN {
    %c1 = arith.constant 127 : i8
    %f1 = arith.bitcast %c1 : i8 to f8E4M3FN
    %r = math.exp %f1 : f8E4M3FN
    tt.return %r : f8E4M3FN
  }
  tt.func @tgt() -> f8E4M3FN {
    %c2 = arith.constant -1 : i8
    %f2 = arith.bitcast %c2 : i8 to f8E4M3FN
    %r = math.exp %f2 : f8E4M3FN
    tt.return %r : f8E4M3FN
  }
}
