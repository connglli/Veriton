// Verify 0-operand pure tt.extern_elementwise works without crashing in SMT and
// Eval, impure extern_elementwise is rejected cleanly, and Eval canonicalizes FP
// NaN inputs matching SMT under --concrete-precheck.
// RUN: %veriton-exec --func=zero_arg %s | grep -q "Status: UB-free"
// RUN: %veriton-eval --eval --func=zero_arg %s | grep -q "Outcome: OK"
// RUN: bash -c '%veriton-exec --func=impure_ext %s; test $? -eq 2'
// RUN: bash -c '%veriton-eval --eval --func=impure_ext %s; test $? -eq 2'
// RUN: %veriton-tv --concrete-precheck %s | grep -q "Transformation seems to be correct!"
module {
  tt.func @zero_arg() -> i32 {
    %r = tt.extern_elementwise {libname = "", libpath = "", pure = true, symbol = "const_ext"} : () -> i32
    tt.return %r : i32
  }
  tt.func @impure_ext(%x: i32) -> i32 {
    %r = tt.extern_elementwise %x {libname = "", libpath = "", pure = false, symbol = "side_effect"} : (i32) -> i32
    tt.return %r : i32
  }
  tt.func @src() -> f32 {
    %c = arith.constant 2143289344 : i32
    %f = arith.bitcast %c : i32 to f32
    %r = tt.extern_elementwise %f {libname = "", libpath = "", pure = true, symbol = "f_ext"} : (f32) -> f32
    tt.return %r : f32
  }
  tt.func @tgt() -> f32 {
    %c = arith.constant 2143289344 : i32
    %f = arith.bitcast %c : i32 to f32
    %nf = arith.negf %f : f32
    %r = tt.extern_elementwise %nf {libname = "", libpath = "", pure = true, symbol = "f_ext"} : (f32) -> f32
    tt.return %r : f32
  }
}
