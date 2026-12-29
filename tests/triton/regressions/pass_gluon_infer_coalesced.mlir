// Upstream Triton compiler pass test: test/Gluon/infer_coalesced_encoding.mlir (chunk 1)
// Verifies --passes=gluon-infer-coalesced-encodings preserves semantics (1 functions verified).
// PASSES: gluon-infer-coalesced-encodings
// TEST-ARGS: --unroll=4
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:80", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @atomic_load_store_coalesced(%ptr: !tt.ptr<i8> {tt.divisibility = 16 : i32}) {
    %offsets = tt.make_range {end = 2048 : i32, start = 0 : i32} : tensor<2048xi32, #gluon.coalesced_encoding>
    %base = tt.splat %ptr : !tt.ptr<i8> -> tensor<2048x!tt.ptr<i8>, #gluon.coalesced_encoding>
    %ptrs = tt.addptr %base, %offsets : tensor<2048x!tt.ptr<i8>, #gluon.coalesced_encoding>, tensor<2048xi32, #gluon.coalesced_encoding>
    %loaded = tt.atomic_load acquire, gpu, %ptrs : (tensor<2048x!tt.ptr<i8>, #gluon.coalesced_encoding>) -> tensor<2048xi8, #gluon.coalesced_encoding>
    tt.atomic_store release, gpu, %ptrs, %loaded : tensor<2048x!tt.ptr<i8>, #gluon.coalesced_encoding>
    tt.return
  }
}
