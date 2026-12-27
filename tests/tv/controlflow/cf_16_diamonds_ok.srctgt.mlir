// Sound: 16 chained cf.cond_br diamonds (65,536 paths under DFS) reconstructing the low 16 bits
// of %x verify linearly via topological CFG merging.
module {
  tt.func public @src(%x: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %m0 = arith.constant 1 : i32
    %m1 = arith.constant 2 : i32
    %m2 = arith.constant 4 : i32
    %m3 = arith.constant 8 : i32
    %m4 = arith.constant 16 : i32
    %m5 = arith.constant 32 : i32
    %m6 = arith.constant 64 : i32
    %m7 = arith.constant 128 : i32
    %m8 = arith.constant 256 : i32
    %m9 = arith.constant 512 : i32
    %m10 = arith.constant 1024 : i32
    %m11 = arith.constant 2048 : i32
    %m12 = arith.constant 4096 : i32
    %m13 = arith.constant 8192 : i32
    %m14 = arith.constant 16384 : i32
    %m15 = arith.constant 32768 : i32
    %b0 = arith.trunci %x : i32 to i1
    cf.cond_br %b0, ^t0, ^f0
  ^t0:
    %v0t = arith.ori %c0, %m0 : i32
    cf.br ^j0(%v0t : i32)
  ^f0:
    cf.br ^j0(%c0 : i32)
  ^j0(%a0: i32):
    %s1 = arith.shrui %x, %c1 : i32
    %b1 = arith.trunci %s1 : i32 to i1
    cf.cond_br %b1, ^t1, ^f1
  ^t1:
    %v1t = arith.ori %a0, %m1 : i32
    cf.br ^j1(%v1t : i32)
  ^f1:
    cf.br ^j1(%a0 : i32)
  ^j1(%a1: i32):
    %s2 = arith.shrui %s1, %c1 : i32
    %b2 = arith.trunci %s2 : i32 to i1
    cf.cond_br %b2, ^t2, ^f2
  ^t2:
    %v2t = arith.ori %a1, %m2 : i32
    cf.br ^j2(%v2t : i32)
  ^f2:
    cf.br ^j2(%a1 : i32)
  ^j2(%a2: i32):
    %s3 = arith.shrui %s2, %c1 : i32
    %b3 = arith.trunci %s3 : i32 to i1
    cf.cond_br %b3, ^t3, ^f3
  ^t3:
    %v3t = arith.ori %a2, %m3 : i32
    cf.br ^j3(%v3t : i32)
  ^f3:
    cf.br ^j3(%a2 : i32)
  ^j3(%a3: i32):
    %s4 = arith.shrui %s3, %c1 : i32
    %b4 = arith.trunci %s4 : i32 to i1
    cf.cond_br %b4, ^t4, ^f4
  ^t4:
    %v4t = arith.ori %a3, %m4 : i32
    cf.br ^j4(%v4t : i32)
  ^f4:
    cf.br ^j4(%a3 : i32)
  ^j4(%a4: i32):
    %s5 = arith.shrui %s4, %c1 : i32
    %b5 = arith.trunci %s5 : i32 to i1
    cf.cond_br %b5, ^t5, ^f5
  ^t5:
    %v5t = arith.ori %a4, %m5 : i32
    cf.br ^j5(%v5t : i32)
  ^f5:
    cf.br ^j5(%a4 : i32)
  ^j5(%a5: i32):
    %s6 = arith.shrui %s5, %c1 : i32
    %b6 = arith.trunci %s6 : i32 to i1
    cf.cond_br %b6, ^t6, ^f6
  ^t6:
    %v6t = arith.ori %a5, %m6 : i32
    cf.br ^j6(%v6t : i32)
  ^f6:
    cf.br ^j6(%a5 : i32)
  ^j6(%a6: i32):
    %s7 = arith.shrui %s6, %c1 : i32
    %b7 = arith.trunci %s7 : i32 to i1
    cf.cond_br %b7, ^t7, ^f7
  ^t7:
    %v7t = arith.ori %a6, %m7 : i32
    cf.br ^j7(%v7t : i32)
  ^f7:
    cf.br ^j7(%a6 : i32)
  ^j7(%a7: i32):
    %s8 = arith.shrui %s7, %c1 : i32
    %b8 = arith.trunci %s8 : i32 to i1
    cf.cond_br %b8, ^t8, ^f8
  ^t8:
    %v8t = arith.ori %a7, %m8 : i32
    cf.br ^j8(%v8t : i32)
  ^f8:
    cf.br ^j8(%a7 : i32)
  ^j8(%a8: i32):
    %s9 = arith.shrui %s8, %c1 : i32
    %b9 = arith.trunci %s9 : i32 to i1
    cf.cond_br %b9, ^t9, ^f9
  ^t9:
    %v9t = arith.ori %a8, %m9 : i32
    cf.br ^j9(%v9t : i32)
  ^f9:
    cf.br ^j9(%a8 : i32)
  ^j9(%a9: i32):
    %s10 = arith.shrui %s9, %c1 : i32
    %b10 = arith.trunci %s10 : i32 to i1
    cf.cond_br %b10, ^t10, ^f10
  ^t10:
    %v10t = arith.ori %a9, %m10 : i32
    cf.br ^j10(%v10t : i32)
  ^f10:
    cf.br ^j10(%a9 : i32)
  ^j10(%a10: i32):
    %s11 = arith.shrui %s10, %c1 : i32
    %b11 = arith.trunci %s11 : i32 to i1
    cf.cond_br %b11, ^t11, ^f11
  ^t11:
    %v11t = arith.ori %a10, %m11 : i32
    cf.br ^j11(%v11t : i32)
  ^f11:
    cf.br ^j11(%a10 : i32)
  ^j11(%a11: i32):
    %s12 = arith.shrui %s11, %c1 : i32
    %b12 = arith.trunci %s12 : i32 to i1
    cf.cond_br %b12, ^t12, ^f12
  ^t12:
    %v12t = arith.ori %a11, %m12 : i32
    cf.br ^j12(%v12t : i32)
  ^f12:
    cf.br ^j12(%a11 : i32)
  ^j12(%a12: i32):
    %s13 = arith.shrui %s12, %c1 : i32
    %b13 = arith.trunci %s13 : i32 to i1
    cf.cond_br %b13, ^t13, ^f13
  ^t13:
    %v13t = arith.ori %a12, %m13 : i32
    cf.br ^j13(%v13t : i32)
  ^f13:
    cf.br ^j13(%a12 : i32)
  ^j13(%a13: i32):
    %s14 = arith.shrui %s13, %c1 : i32
    %b14 = arith.trunci %s14 : i32 to i1
    cf.cond_br %b14, ^t14, ^f14
  ^t14:
    %v14t = arith.ori %a13, %m14 : i32
    cf.br ^j14(%v14t : i32)
  ^f14:
    cf.br ^j14(%a13 : i32)
  ^j14(%a14: i32):
    %s15 = arith.shrui %s14, %c1 : i32
    %b15 = arith.trunci %s15 : i32 to i1
    cf.cond_br %b15, ^t15, ^f15
  ^t15:
    %v15t = arith.ori %a14, %m15 : i32
    cf.br ^j15(%v15t : i32)
  ^f15:
    cf.br ^j15(%a14 : i32)
  ^j15(%a15: i32):
    tt.return %a15 : i32
  }

  tt.func public @tgt(%x: i32) -> i32 {
    %mask = arith.constant 65535 : i32
    %res = arith.andi %x, %mask : i32
    tt.return %res : i32
  }
}
