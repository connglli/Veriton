// Buggy target: sign-extending uint8(200) yields -56 -> 0 loop iterations.
module {
  tt.func public @k_u8_ub(%ub_ptr: !tt.ptr<i8>, %out_ptr: !tt.ptr<i32>) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %ub8 = tt.load %ub_ptr : !tt.ptr<i8>
    %ub = arith.extsi %ub8 : i8 to i32
    %c4 = arith.constant 4 : i32
    %lim = arith.minsi %ub, %c4 : i32
    %res = scf.for %i = %c0 to %lim step %c1 iter_args(%acc = %c0) -> (i32) : i32 {
      %n = arith.addi %acc, %c1 : i32
      scf.yield %n : i32
    }
    tt.store %out_ptr, %res : !tt.ptr<i32>
    tt.return
  }
}
