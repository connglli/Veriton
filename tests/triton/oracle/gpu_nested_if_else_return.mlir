// Upstream Triton executable test: python/test/unit/language/test_core.py (test_nested_if_else_return)
// Live GPU vs veriton-eval bit-exact cross-check on 3-level nested scf.if with runtime conditions.
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:i32:1,0,0,1 --arg=1=buf:i32:1,1,0,0 --arg=2=buf:i32:0,1,1,0 --arg=3=buf:i32:4 %s | grep -q "ORACLE_MATCH"
module {
  tt.func public @k_nested_if(%C1: !tt.ptr<i32>, %C2: !tt.ptr<i32>, %C3: !tt.ptr<i32>, %O: !tt.ptr<i32>) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c4 = arith.constant 4 : i32
    %k1 = arith.constant 11 : i32
    %k2 = arith.constant 22 : i32
    %k3 = arith.constant 33 : i32
    %k4 = arith.constant 44 : i32
    scf.for %i = %c0 to %c4 step %c1 : i32 {
      %p1 = tt.addptr %C1, %i : !tt.ptr<i32>, i32
      %p2 = tt.addptr %C2, %i : !tt.ptr<i32>, i32
      %p3 = tt.addptr %C3, %i : !tt.ptr<i32>, i32
      %v1 = tt.load %p1 : !tt.ptr<i32>
      %v2 = tt.load %p2 : !tt.ptr<i32>
      %v3 = tt.load %p3 : !tt.ptr<i32>
      %b1 = arith.cmpi ne, %v1, %c0 : i32
      %b2 = arith.cmpi ne, %v2, %c0 : i32
      %b3 = arith.cmpi ne, %v3, %c0 : i32
      %r = scf.if %b1 -> (i32) {
        %r1 = scf.if %b2 -> (i32) {
          scf.yield %k1 : i32
        } else {
          %r2 = scf.if %b3 -> (i32) {
            scf.yield %k2 : i32
          } else {
            scf.yield %k3 : i32
          }
          scf.yield %r2 : i32
        }
        scf.yield %r1 : i32
      } else {
        scf.yield %k4 : i32
      }
      %op = tt.addptr %O, %i : !tt.ptr<i32>, i32
      tt.store %op, %r : !tt.ptr<i32>
    }
    tt.return
  }
}
