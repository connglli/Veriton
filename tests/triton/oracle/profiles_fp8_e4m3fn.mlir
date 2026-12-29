// Upstream Triton hardware-independent target profile compilation & verification check.
// Compiles FP8 E4M3FN conversion IR across Ada (sm89), Hopper (sm90), Blackwell (sm100),
// and AMD CDNA3 (gfx942), and verifies default TTIR optimization with veriton-tv.
// REQUIRES: triton-python
// RUN: %triton-exec --compile-only --profile=sm89 %s | grep -q "COMPILED profile=sm89"
// RUN: %triton-exec --compile-only --profile=sm90 %s | grep -q "COMPILED profile=sm90"
// RUN: %triton-exec --compile-only --profile=sm100 %s | grep -q "COMPILED profile=sm100"
// RUN: %triton-exec --compile-only --profile=gfx942 %s | grep -q "COMPILED profile=gfx942"
// RUN: %veriton-tv %s > %t.1
// RUN: grep -q "0 incorrect transformations" %t.1 && grep -q "0 failed-to-prove transformations" %t.1 && grep -q "0 Veriton errors" %t.1
module {
  tt.func public @k_f8e4_to_f32(%src: !tt.ptr<f8E4M3FN> {tt.divisibility = 16 : i32},
                                %dst: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    %off = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %sb = tt.splat %src : !tt.ptr<f8E4M3FN> -> tensor<16x!tt.ptr<f8E4M3FN>>
    %sp = tt.addptr %sb, %off : tensor<16x!tt.ptr<f8E4M3FN>>, tensor<16xi32>
    %x = tt.load %sp : tensor<16x!tt.ptr<f8E4M3FN>>
    %y = tt.fp_to_fp %x : tensor<16xf8E4M3FN> -> tensor<16xf32>
    %db = tt.splat %dst : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
    %dp = tt.addptr %db, %off : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    tt.store %dp, %y : tensor<16x!tt.ptr<f32>>
    tt.return
  }
}
