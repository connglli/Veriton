// Upstream Triton executable test: python/test/unit/language/test_standard.py (test_swizzle2d)
// Live GPU vs veriton-eval bit-exact cross-check on exact 5x7 (size_g=3) swizzle2d permutation.
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:i32:35 --arg=1=i32:5 --arg=2=i32:7 --arg=3=i32:3 %s | grep -q "ORACLE_MATCH"
module {
  tt.func public @k_swizzle2d(%out: !tt.ptr<i32>, %size_i: i32, %size_j: i32, %size_g: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    scf.for %i = %c0 to %size_i step %c1 : i32 {
      scf.for %j = %c0 to %size_j step %c1 : i32 {
        %ij = arith.muli %i, %size_j : i32
        %id = arith.addi %ij, %j : i32
        %num_per_g = arith.muli %size_g, %size_j : i32
        %group_id = arith.divsi %id, %num_per_g : i32
        %first_i = arith.muli %group_id, %size_g : i32
        %rem_i = arith.subi %size_i, %first_i : i32
        %group_sz = arith.minsi %rem_i, %size_g : i32
        %mod_g = arith.remsi %id, %num_per_g : i32
        %in_g = arith.remsi %mod_g, %group_sz : i32
        %new_i = arith.addi %first_i, %in_g : i32
        %new_j = arith.divsi %mod_g, %group_sz : i32
        %ni_j = arith.muli %new_i, %size_j : i32
        %p0 = tt.addptr %out, %ni_j : !tt.ptr<i32>, i32
        %p1 = tt.addptr %p0, %new_j : !tt.ptr<i32>, i32
        tt.store %p1, %id : !tt.ptr<i32>
      }
    }
    tt.return
  }
}
