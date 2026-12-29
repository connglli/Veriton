// Upstream Triton executable test: python/test/unit/language/test_standard.py (test_swizzle2d)
// Checks exact 5x7 (size_g=3) swizzle2d permutation table via veriton-eval --eval --dump-mem:
//   row 0: [0, 3, 6, 9, 12, 15, 18]
//   row 4: [22, 24, 26, 28, 30, 32, 34]
// and verifies symbolic execution on a small pinned 2x2 grid with veriton-exec.
// RUN: %veriton-eval --eval --dump-mem --arg=0=0x10000 --arg=1=5 --arg=2=7 --arg=3=3 %s | grep -q "mem\[0x10004\] = 0x03"
// RUN: %veriton-eval --eval --dump-mem --arg=0=0x10000 --arg=1=5 --arg=2=7 --arg=3=3 %s | grep -q "mem\[0x10018\] = 0x12"
// RUN: %veriton-eval --eval --dump-mem --arg=0=0x10000 --arg=1=5 --arg=2=7 --arg=3=3 %s | grep -q "mem\[0x10070\] = 0x16"
// RUN: %veriton-eval --eval --dump-mem --arg=0=0x10000 --arg=1=5 --arg=2=7 --arg=3=3 %s | grep -q "mem\[0x10088\] = 0x22"
// RUN: %veriton-exec --arg=0=0x10000 --arg=1=2 --arg=2=2 --arg=3=1 %s | grep -q "Sample defined execution"
module {
  tt.func public @swizzle2d(%out: !tt.ptr<i32>, %size_i: i32, %size_j: i32, %size_g: i32) {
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
        %dst_off = arith.addi %ni_j, %new_j : i32
        %dst = tt.addptr %out, %dst_off : !tt.ptr<i32>, i32
        tt.store %dst, %id : !tt.ptr<i32>
      }
    }
    tt.return
  }
}
