// Verify scf.for with unsigned [0, UINT64_MAX, step=2] and signed
// [INT64_MIN, INT64_MAX, step=2] do not overflow the constant trip-count
// computation and falsely skip the loop.
// RUN: bash -c 'out=$(%veriton-exec --unroll=4 %s); rc=$?; test "$rc" -eq 2 && test "$(echo "$out" | grep -c "No terminating path within --unroll=4")" -eq 2'
module {
  tt.func @u64_max_step2() -> i64 {
    %c0 = arith.constant 0 : i64
    %cmax = arith.constant -1 : i64
    %c2 = arith.constant 2 : i64
    %res = scf.for %i = %c0 to %cmax step %c2 iter_args(%acc = %c0) -> (i64) : i64 {
      %n = arith.addi %acc, %i : i64
      scf.yield %n : i64
    } {unsignedCmp}
    tt.return %res : i64
  }

  tt.func @i64_full_range_step2() -> i64 {
    %cmin = arith.constant -9223372036854775808 : i64
    %cmax = arith.constant 9223372036854775807 : i64
    %c2 = arith.constant 2 : i64
    %c0 = arith.constant 0 : i64
    %res = scf.for %i = %cmin to %cmax step %c2 iter_args(%acc = %c0) -> (i64) : i64 {
      %n = arith.addi %acc, %i : i64
      scf.yield %n : i64
    }
    tt.return %res : i64
  }
}
