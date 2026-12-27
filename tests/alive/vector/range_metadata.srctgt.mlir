// Ported from Alive2: alive-tv/vector/range_metadata.srctgt.ll
module {
  tt.func public @src(%x: !tt.ptr<i8>) -> i1 {
    %rng = tt.make_range {start = 0 : i32, end = 2 : i32} : tensor<2xi32>
    %sp = tt.splat %x : !tt.ptr<i8> -> tensor<2x!tt.ptr<i8>>
    %ptrs = tt.addptr %sp, %rng : tensor<2x!tt.ptr<i8>>, tensor<2xi32>
    %y = tt.load %ptrs : tensor<2x!tt.ptr<i8>>
    // !range !{i8 0, i8 10}: each element in [0, 10)
    %c10 = arith.constant dense<10> : tensor<2xi8>
    %inrng = arith.cmpi ult, %y, %c10 : tensor<2xi8>
    %idx0 = arith.constant dense<[0]> : tensor<1xi32>
    %idx1 = arith.constant dense<[1]> : tensor<1xi32>
    %c0v = tt.gather %inrng[%idx0] {axis = 0 : i32} : (tensor<2xi1>, tensor<1xi32>) -> tensor<1xi1>
    %c1v = tt.gather %inrng[%idx1] {axis = 0 : i32} : (tensor<2xi1>, tensor<1xi32>) -> tensor<1xi1>
    %b0 = tt.unsplat %c0v : tensor<1xi1>
    %b1 = tt.unsplat %c1v : tensor<1xi1>
    llvm.intr.assume %b0 : i1
    llvm.intr.assume %b1 : i1
    %v0t = tt.gather %y[%idx0] {axis = 0 : i32} : (tensor<2xi8>, tensor<1xi32>) -> tensor<1xi8>
    %v = tt.unsplat %v0t : tensor<1xi8>
    %c9 = arith.constant 9 : i8
    %r = arith.cmpi ule, %v, %c9 : i8
    tt.return %r : i1
  }
  tt.func public @tgt(%x: !tt.ptr<i8>) -> i1 {
    %t = arith.constant true
    tt.return %t : i1
  }
}
