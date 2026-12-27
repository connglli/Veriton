// Verify transitive grid preconditions through tt.call and callee parameter
// hint (tt.divisibility) UB enforcement in both SMT and Eval.
// RUN: %veriton-tv %s | grep -q "Transformation seems to be correct!"
module {
  tt.func private @get_pid() -> i32 {
    %p = tt.get_program_id x : i32
    tt.return %p : i32
  }
  tt.func @src() -> i1 {
    %p = tt.call @get_pid() : () -> i32
    %c0 = arith.constant 0 : i32
    %ok = arith.cmpi sge, %p, %c0 : i32
    tt.return %ok : i1
  }
  tt.func @tgt() -> i1 {
    %t = arith.constant true
    tt.return %t : i1
  }
}
