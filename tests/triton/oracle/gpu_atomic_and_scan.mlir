// Upstream Triton executable regressions:
//   - python/test/unit/language/test_core.py (test_constexpr_if_return #4883, atomic_rmw/cas, reverse cumsum)
// Live GPU vs veriton-eval bit-exact cross-check using single-element buf:i32:[...] and evalbuf.
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:i32:[3] --arg=1=buf:i32:[-1] --arg=2=buf:i32:1,2,3,4,5,6,7,8 --arg=3=buf:i32:8 %s | grep -q "ORACLE_MATCH"
module {
  tt.func public @k_atomic_and_revscan(%sem: !tt.ptr<i32>, %out: !tt.ptr<i32>, %in_s: !tt.ptr<i32>, %out_s: !tt.ptr<i32>) {
    %c1 = arith.constant 1 : i32
    %c4 = arith.constant 4 : i32
    %prev = tt.atomic_rmw add, acq_rel, gpu, %sem, %c1 : (!tt.ptr<i32>, i32) -> i32
    %next = arith.addi %prev, %c1 : i32
    %done = arith.cmpi eq, %next, %c4 : i32
    scf.if %done {
      %pid = tt.get_program_id x : i32
      %v = arith.addi %pid, %prev : i32
      tt.store %out, %v : !tt.ptr<i32>
    }
    %off = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
    %ib = tt.splat %in_s : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
    %ip = tt.addptr %ib, %off : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
    %x = tt.load %ip : tensor<8x!tt.ptr<i32>>
    %rs = "tt.scan"(%x) <{axis = 0 : i32, reverse = true}> ({
    ^bb0(%a: i32, %b: i32):
      %s = arith.addi %a, %b : i32
      tt.scan.return %s : i32
    }) : (tensor<8xi32>) -> tensor<8xi32>
    %ob = tt.splat %out_s : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
    %op = tt.addptr %ob, %off : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
    tt.store %op, %rs : tensor<8x!tt.ptr<i32>>
    tt.return
  }
}
