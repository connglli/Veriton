// Upstream Triton executable test: python/test/unit/language/test_core.py (test_ptr_sub_unsigned_offset)
// Verifies X + 6 - i.to(uint8) reads descending elements [6, 5, 4, 3] via veriton-eval (--mem) and veriton-exec.
// RUN: %veriton-eval --eval --arg=0=0x10000 --mem=0x10000=00000000010000000200000003000000040000000500000006000000 %s | grep -q "ret_0 = \[0x6, 0x5, 0x4, 0x3\]"
// RUN: %veriton-exec %s | grep -q "Sample defined execution"
module {
  tt.func public @ptr_sub_u8(%base: !tt.ptr<i32>) -> tensor<4xi32> {
    %c6 = arith.constant dense<6> : tensor<4xi32>
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %u8 = arith.trunci %r : tensor<4xi32> to tensor<4xi8>
    %ext = arith.extui %u8 : tensor<4xi8> to tensor<4xi32>
    %off = arith.subi %c6, %ext : tensor<4xi32>
    %bp = tt.splat %base : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %ptrs = tt.addptr %bp, %off : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %v = tt.load %ptrs : tensor<4x!tt.ptr<i32>>
    tt.return %v : tensor<4xi32>
  }
}
