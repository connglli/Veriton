// Upstream Triton executable test: python/test/unit/language/test_core.py (test_strided_load, test_indirect_load/store)
// Verifies strided 2D load and indirect indexed gather/scatter via veriton-eval & veriton-exec.
// RUN: %veriton-eval --eval --dump-mem --arg=0=0x10000 --arg=1=0x20000 --mem=0x10000=0a000000140000001e00000028000000320000003c0000004600000050000000 %s | grep -q "ret_0 = \[0xa, 0x1e, 0x32, 0x46\]"
// RUN: %veriton-eval --eval --dump-mem --arg=0=0x10000 --arg=1=0x20000 --mem=0x10000=0a000000140000001e00000028000000320000003c0000004600000050000000 %s | grep -q "mem\[0x2000c\] = 0x0a"
// RUN: %veriton-exec %s | grep -q "Sample defined execution"
module {
  tt.func public @strided_indirect(%src: !tt.ptr<i32>, %dst: !tt.ptr<i32>) -> tensor<4xi32> {
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %c2 = arith.constant dense<2> : tensor<4xi32>
    %c3 = arith.constant dense<3> : tensor<4xi32>
    %soffs = arith.muli %r, %c2 : tensor<4xi32>
    %sb = tt.splat %src : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %sp = tt.addptr %sb, %soffs : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %v = tt.load %sp : tensor<4x!tt.ptr<i32>>
    %doffs = arith.subi %c3, %r : tensor<4xi32>
    %db = tt.splat %dst : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %dp = tt.addptr %db, %doffs : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    tt.store %dp, %v : tensor<4x!tt.ptr<i32>>
    tt.return %v : tensor<4xi32>
  }
}
