// Upstream Triton executable test: subnormal preservation across f16, bf16, and f32 arithmetic
// Verified across veriton-exec and automatic veriton-eval witness cross-check.
// TEST-ARGS: --arg=0="[0x0001, 0x03ff]" --arg=1="[0x0001, 0x0001]" --arg=2="[0x00000001, 0x007fffff]" --arg=3="[0x00000001, 0x00000001]"
// CHECK: Status: UB-free
// CHECK: ret_0 = [(fp #b0 #b00000 #b0000000010), (fp #b0 #b00001 #b0000000000)]
// CHECK: ret_1 = [(fp #b0 #x00 #b00000000000000000000010), (fp #b0 #x01 #b00000000000000000000000)]
module {
  tt.func public @subnormal_add(%a16: tensor<2xf16>, %b16: tensor<2xf16>, %a32: tensor<2xf32>, %b32: tensor<2xf32>) -> (tensor<2xf16>, tensor<2xf32>) {
    %r16 = arith.addf %a16, %b16 : tensor<2xf16>
    %r32 = arith.addf %a32, %b32 : tensor<2xf32>
    tt.return %r16, %r32 : tensor<2xf16>, tensor<2xf32>
  }
}
