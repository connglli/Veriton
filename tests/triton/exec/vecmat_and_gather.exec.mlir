// Upstream Triton executable tests:
//   - python/test/regression/test_functional_regressions.py (test_vecmat)
//   - python/test/unit/language/test_core.py (test_gather, join/split/cat)
// Verified symbolically with veriton-exec and concretely with veriton-eval on non-zero tensors.
// RUN: %veriton-exec --check-ub --check-poison --cex-full --func=vecmat_i32 --arg=0="[1,2,3,4,5,6,7,8]" --arg=1="[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]" %s | grep -qF "ret_0 = [#x00000001, #x00000003, #x00000006, #x00000008]"
// RUN: %veriton-eval --eval --cex-full --func=vecmat_i32 --arg=0="[1,2,3,4,5,6,7,8]" --arg=1="[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]" %s | grep -qF "ret_0 = [0x1, 0x3, 0x6, 0x8]"
// RUN: %veriton-exec --check-ub --check-poison --cex-full --func=gather_2d --arg=0="[10,11,12,13,20,21,22,23,30,31,32,33,40,41,42,43]" --arg=1="[3,2,1,0,1,1,2,2,0,3,0,3,2,0,3,1]" %s | grep -qF "ret_0 = [#x0000000d, #x0000000c, #x0000000b, #x0000000a, #x00000015, #x00000015, #x00000016, #x00000016, #x0000001e, #x00000021, #x0000001e, #x00000021, #x0000002a, #x00000028, #x0000002b, #x00000029]"
// RUN: %veriton-eval --eval --cex-full --func=gather_2d --arg=0="[10,11,12,13,20,21,22,23,30,31,32,33,40,41,42,43]" --arg=1="[3,2,1,0,1,1,2,2,0,3,0,3,2,0,3,1]" %s | grep -qF "ret_0 = [0xd, 0xc, 0xb, 0xa, 0x15, 0x15, 0x16, 0x16, 0x1e, 0x21, 0x1e, 0x21, 0x2a, 0x28, 0x2b, 0x29]"
// RUN: %veriton-exec --check-ub --check-poison --cex-full --func=join_split_cat --arg=0="[1,2,3,4]" --arg=1="[5,6,7,8]" %s | grep -qF "ret_0 = [#x00000005, #x00000006, #x00000007, #x00000008, #x00000001, #x00000002, #x00000003, #x00000004]"
// RUN: %veriton-eval --eval --cex-full --func=join_split_cat --arg=0="[1,2,3,4]" --arg=1="[5,6,7,8]" %s | grep -qF "ret_0 = [0x5, 0x6, 0x7, 0x8, 0x1, 0x2, 0x3, 0x4]"
module {
  tt.func public @vecmat_i32(%a: tensor<2x4xi32>, %b: tensor<2x2x4xi32>) -> tensor<2x2xi32> {
    %ae = tt.expand_dims %a {axis = 0 : i32} : tensor<2x4xi32> -> tensor<1x2x4xi32>
    %ab = tt.broadcast %ae : tensor<1x2x4xi32> -> tensor<2x2x4xi32>
    %prod = arith.muli %ab, %b : tensor<2x2x4xi32>
    %sum = "tt.reduce"(%prod) <{axis = 2 : i32}> ({
    ^bb0(%x: i32, %y: i32):
      %s = arith.addi %x, %y : i32
      tt.reduce.return %s : i32
    }) : (tensor<2x2x4xi32>) -> tensor<2x2xi32>
    %out = tt.trans %sum {order = array<i32: 1, 0>} : tensor<2x2xi32> -> tensor<2x2xi32>
    tt.return %out : tensor<2x2xi32>
  }

  tt.func public @gather_2d(%src: tensor<4x4xi32>, %idx: tensor<4x4xi32>) -> tensor<4x4xi32> {
    %c3 = arith.constant dense<3> : tensor<4x4xi32>
    %safe = arith.andi %idx, %c3 : tensor<4x4xi32>
    %out = tt.gather %src[%safe] {axis = 1 : i32} : (tensor<4x4xi32>, tensor<4x4xi32>) -> tensor<4x4xi32>
    tt.return %out : tensor<4x4xi32>
  }

  tt.func public @join_split_cat(%a: tensor<4xi32>, %b: tensor<4xi32>) -> tensor<8xi32> {
    %j = tt.join %a, %b : tensor<4xi32> -> tensor<4x2xi32>
    %s0, %s1 = tt.split %j : tensor<4x2xi32> -> tensor<4xi32>
    %swapped = tt.join %s1, %s0 : tensor<4xi32> -> tensor<4x2xi32>
    %tr = tt.trans %swapped {order = array<i32: 1, 0>} : tensor<4x2xi32> -> tensor<2x4xi32>
    %c = tt.reshape %tr : tensor<2x4xi32> -> tensor<8xi32>
    tt.return %c : tensor<8xi32>
  }
}
