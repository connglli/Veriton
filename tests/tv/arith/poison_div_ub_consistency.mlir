// Verifies SMT and Eval agree on poison-LHS division/remainder UB:
// divui(poison, 0) is UB and divsi(poison, -1) is UB.
// RUN: %veriton-tv --concrete-precheck %s | grep -q "Transformation seems to be correct!"
// RUN: not %veriton-eval --eval --func=src --arg=0=0 %s | grep -q "Outcome: UB"
// RUN: not %veriton-eval --eval --func=divsi_poison_neg1 %s | grep -q "Outcome: UB"
// RUN: not %veriton-exec --func=divsi_poison_neg1 %s | grep -q "Status: Always UB"
module {
  tt.func public @src(%x: i32) -> i32 {
    %p = ub.poison : i32
    %q = arith.divui %p, %x : i32
    tt.return %q : i32
  }

  tt.func public @tgt(%x: i32) -> i32 {
    %c1 = arith.constant 1 : i32
    %q = arith.divui %c1, %x : i32
    tt.return %q : i32
  }

  tt.func public @divsi_poison_neg1() -> i32 {
    %p = ub.poison : i32
    %m1 = arith.constant -1 : i32
    %q = arith.divsi %p, %m1 : i32
    tt.return %q : i32
  }
}
