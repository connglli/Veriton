// Ported from Alive2: alive-tv/bugs/pr46591.srctgt.ll
// ERROR: Source is more defined than target
module {
  tt.func public @src(%v0: i32, %v1: i32, %src_p: !tt.ptr<i8>, %dst_p: !tt.ptr<i8>) {
    %cm1 = arith.constant -1 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %o1 = arith.constant 1 : i64
    %o2 = arith.constant 2 : i64
    %o3 = arith.constant 3 : i64

    %tmp = arith.addi %v0, %cm1 overflow<nuw> : i32
    %tmp1 = arith.addi %v1, %tmp overflow<nuw> : i32
    %tmp2 = arith.extui %tmp1 : i32 to i64
    %tmp3 = tt.addptr %src_p, %tmp2 : !tt.ptr<i8>, i64
    %b0 = tt.load %tmp3 : !tt.ptr<i8>

    %tmp5 = arith.addi %v1, %v0 overflow<nuw> : i32
    %tmp6 = arith.extui %tmp5 : i32 to i64
    %tmp7 = tt.addptr %src_p, %tmp6 : !tt.ptr<i8>, i64
    %b1 = tt.load %tmp7 : !tt.ptr<i8>

    %tmp9 = arith.addi %v0, %c1 overflow<nuw> : i32
    %tmp10 = arith.addi %v1, %tmp9 overflow<nuw> : i32
    %tmp11 = arith.extui %tmp10 : i32 to i64
    %tmp12 = tt.addptr %src_p, %tmp11 : !tt.ptr<i8>, i64
    %b2 = tt.load %tmp12 : !tt.ptr<i8>

    %tmp14 = arith.addi %v0, %c2 overflow<nuw> : i32
    %tmp15 = arith.addi %v1, %tmp14 overflow<nuw> : i32
    %tmp16 = arith.extui %tmp15 : i32 to i64
    %tmp17 = tt.addptr %src_p, %tmp16 : !tt.ptr<i8>, i64
    %b3 = tt.load %tmp17 : !tt.ptr<i8>

    tt.store %dst_p, %b0 : !tt.ptr<i8>
    %d1 = tt.addptr %dst_p, %o1 : !tt.ptr<i8>, i64
    tt.store %d1, %b1 : !tt.ptr<i8>
    %d2 = tt.addptr %dst_p, %o2 : !tt.ptr<i8>, i64
    tt.store %d2, %b2 : !tt.ptr<i8>
    %d3 = tt.addptr %dst_p, %o3 : !tt.ptr<i8>, i64
    tt.store %d3, %b3 : !tt.ptr<i8>
    tt.return
  }
  tt.func public @tgt(%v0: i32, %v1: i32, %src_p: !tt.ptr<i8>, %dst_p: !tt.ptr<i8>) {
    %cm1 = arith.constant -1 : i32
    %tmp = arith.addi %v0, %cm1 overflow<nuw> : i32
    %tmp1 = arith.addi %v1, %tmp overflow<nuw> : i32
    %tmp2 = arith.extui %tmp1 : i32 to i64
    %tmp3 = tt.addptr %src_p, %tmp2 : !tt.ptr<i8>, i64
    %rng = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %sbase = tt.splat %tmp3 : !tt.ptr<i8> -> tensor<4x!tt.ptr<i8>>
    %sptrs = tt.addptr %sbase, %rng : tensor<4x!tt.ptr<i8>>, tensor<4xi32>
    %vals = tt.load %sptrs : tensor<4x!tt.ptr<i8>>
    %dbase = tt.splat %dst_p : !tt.ptr<i8> -> tensor<4x!tt.ptr<i8>>
    %dptrs = tt.addptr %dbase, %rng : tensor<4x!tt.ptr<i8>>, tensor<4xi32>
    tt.store %dptrs, %vals : tensor<4x!tt.ptr<i8>>
    tt.return
  }
}
