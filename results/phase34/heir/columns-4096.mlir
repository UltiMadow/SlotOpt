!Z36028797018652673_i64 = !mod_arith.int<36028797018652673 : i64>
#inverse_canonical_encoding = #lwe.inverse_canonical_encoding<scaling_factor = 45>
#key = #lwe.key<>
#layout = #tensor_ext.layout<"{ [i0] -> [ct, slot] : ct = 0 and 0 <= i0 <= 3 and 0 <= slot <= 4095 and 16*floor((3 - i0 + slot)/16) <= -i0 + slot }">
#modulus_chain_L0_C0 = #lwe.modulus_chain<elements = <36028797018652673 : i64>, current = 0>
#ring_f64_1_x8192 = #polynomial.ring<coefficientType = f64, polynomialModulus = <1 + x**8192>>
!rns_L0 = !rns.rns<!Z36028797018652673_i64>
#original_type = #tensor_ext.original_type<originalType = tensor<4xf32>, layout = #layout>
!pt = !lwe.lwe_plaintext<plaintext_space = <ring = #ring_f64_1_x8192, encoding = #inverse_canonical_encoding>>
#ring_rns_L0_1_x8192 = #polynomial.ring<coefficientType = !rns_L0, polynomialModulus = <1 + x**8192>>
!pkey_L0 = !lwe.lwe_public_key<key = #key, ring = #ring_rns_L0_1_x8192>
!skey_L0 = !lwe.lwe_secret_key<key = #key, ring = #ring_rns_L0_1_x8192>
#ciphertext_space_L0 = #lwe.ciphertext_space<ring = #ring_rns_L0_1_x8192, encryption_type = ckks>
!ct_L0 = !lwe.lwe_ciphertext<encoding = #inverse_canonical_encoding, ciphertext_space = #ciphertext_space_L0, key = #key, modulus_chain = #modulus_chain_L0_C0>
module attributes {backend.openfhe, ckks.schemeParam = #ckks.scheme_param<logN = 13, Q = [36028797018652673], P = [1152921504606994433], logDefaultScale = 45>, scheme.actual_slot_count = 4096 : i64, scheme.ckks, scheme.requested_slot_count = 4096 : i64} {
  func.func @main(%arg0: tensor<1x!ct_L0> {heir.kernel_info = {gap_factor = 1 : i64, result_shape = array<i64: 4, 4>}, tensor_ext.original_type = #tensor_ext.original_type<originalType = tensor<4x4xf32>, layout = #tensor_ext.layout<"{ [i0, i1] -> [ct, slot] : ct = 0 and (-4i0 - i1 + slot) mod 16 = 0 and 0 <= i0 <= 3 and 0 <= i1 <= 3 and 0 <= slot <= 4095 }">>}) -> (tensor<1x!ct_L0> {tensor_ext.original_type = #original_type}) attributes {heir.interface = {func_name = "main", input_types = [tensor<4x4xf32>], result_types = [tensor<4xf32>], roles = ["entry", "server.evaluate"]}} {
    %c2 = arith.constant 2 : index
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %extracted = tensor.extract %arg0[%c0] : tensor<1x!ct_L0>
    %ct = ckks.rotate %extracted, %c1 : index : !ct_L0
    %ct_0 = ckks.add %extracted, %ct : (!ct_L0, !ct_L0) -> !ct_L0
    %ct_1 = ckks.rotate %ct_0, %c2 : index : !ct_L0
    %ct_2 = ckks.add %ct_0, %ct_1 : (!ct_L0, !ct_L0) -> !ct_L0
    %0 = tensor.empty() : tensor<1x!ct_L0>
    %ct_3 = ckks.add %ct_2, %ct_2 {heir.kernel_info = {gap_factor = 1 : i64, result_shape = array<i64: 4, 4>}} : (!ct_L0, !ct_L0) -> !ct_L0
    %inserted = tensor.insert %ct_3 into %0[%c0] : tensor<1x!ct_L0>
    return %inserted : tensor<1x!ct_L0>
  }
  func.func @main__encrypt__arg0(%arg0: tensor<4x4xf32>, %pk: !pkey_L0) -> tensor<1x!ct_L0> attributes {heir.interface = {func_name = "main", index = 0 : i64, roles = ["client.encrypt"]}} {
    %c0 = arith.constant 0 : index
    %c4096_i32 = arith.constant 4096 : i32
    %c16_i32 = arith.constant 16 : i32
    %c4_i32 = arith.constant 4 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<1x4096xf32>
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %0 = scf.for %arg1 = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%arg2 = %cst) -> (tensor<1x4096xf32>)  : i32 {
      %1 = arith.muli %arg1, %c4_i32 : i32
      %2 = arith.index_cast %arg1 : i32 to index
      %3 = scf.for %arg3 = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%arg4 = %arg2) -> (tensor<1x4096xf32>)  : i32 {
        %4 = arith.addi %1, %arg3 : i32
        %5 = arith.index_cast %arg3 : i32 to index
        %extracted = tensor.extract %arg0[%2, %5] : tensor<4x4xf32>
        %6 = scf.for %arg5 = %4 to %c4096_i32 step %c16_i32 iter_args(%arg6 = %arg4) -> (tensor<1x4096xf32>)  : i32 {
          %7 = arith.index_cast %arg5 : i32 to index
          %inserted = tensor.insert %extracted into %arg6[%c0, %7] : tensor<1x4096xf32>
          scf.yield %inserted : tensor<1x4096xf32>
        }
        scf.yield %6 : tensor<1x4096xf32>
      }
      scf.yield %3 : tensor<1x4096xf32>
    }
    %extracted_slice = tensor.extract_slice %0[0, 0] [1, 4096] [1, 1] : tensor<1x4096xf32> to tensor<4096xf32>
    %pt = lwe.rlwe_encode %extracted_slice <encoding = #inverse_canonical_encoding, ring = #ring_f64_1_x8192, level = 0, scale = 45> : tensor<4096xf32> -> !pt
    %ct = lwe.rlwe_encrypt %pt, %pk : (!pt, !pkey_L0) -> !ct_L0
    %from_elements = tensor.from_elements %ct : tensor<1x!ct_L0>
    return %from_elements : tensor<1x!ct_L0>
  }
  func.func @main__decrypt__result0(%arg0: tensor<1x!ct_L0>, %sk: !skey_L0) -> tensor<4xf32> attributes {heir.interface = {func_name = "main", index = 0 : i64, roles = ["client.decrypt"]}} {
    %c0 = arith.constant 0 : index
    %c4095_i32 = arith.constant 4095 : i32
    %c4096_i32 = arith.constant 4096 : i32
    %c4_i32 = arith.constant 4 : i32
    %c16_i32 = arith.constant 16 : i32
    %c1_i32 = arith.constant 1 : i32
    %c3_i32 = arith.constant 3 : i32
    %c0_i32 = arith.constant 0 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<4xf32>
    %c-3_i32 = arith.constant -3 : i32
    %extracted = tensor.extract %arg0[%c0] : tensor<1x!ct_L0>
    %pt = lwe.rlwe_decrypt %extracted, %sk : (!ct_L0, !skey_L0) -> !pt
    %0 = lwe.rlwe_decode %pt <encoding = #inverse_canonical_encoding, ring = #ring_f64_1_x8192> : !pt -> tensor<1x4096xf32>
    %1 = scf.for %arg1 = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%arg2 = %cst) -> (tensor<4xf32>)  : i32 {
      %2 = arith.subi %c3_i32, %arg1 : i32
      %3 = arith.addi %arg1, %c-3_i32 : i32
      %4 = scf.for %arg3 = %c0_i32 to %c4096_i32 step %c1_i32 iter_args(%arg4 = %arg2) -> (tensor<4xf32>)  : i32 {
        %5 = arith.subi %c4095_i32, %arg3 : i32
        %6 = arith.addi %3, %5 : i32
        %7 = arith.addi %6, %c3_i32 : i32
        %8 = arith.floordivsi %7, %c16_i32 : i32
        %9 = arith.muli %8, %c16_i32 : i32
        %10 = arith.subi %7, %9 : i32
        %11 = arith.cmpi sge, %10, %c3_i32 : i32
        %12 = scf.if %11 -> (tensor<4xf32>) {
          %13 = arith.index_cast %5 : i32 to index
          %extracted_0 = tensor.extract %0[%c0, %13] : tensor<1x4096xf32>
          %14 = arith.index_cast %2 : i32 to index
          %inserted = tensor.insert %extracted_0 into %arg4[%14] : tensor<4xf32>
          scf.yield %inserted : tensor<4xf32>
        } else {
          scf.yield %arg4 : tensor<4xf32>
        }
        scf.yield %12 : tensor<4xf32>
      }
      scf.yield %4 : tensor<4xf32>
    }
    return %1 : tensor<4xf32>
  }
}
