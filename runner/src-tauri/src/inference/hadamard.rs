//! Walsh-Hadamard Transform (ConvRot) for INT8 Quantized Tensor Inferences in Candle.
//! Ported under Apache-2.0 from comfy-kitchen (Copyright 2024 Comfy-Org).
//!
//! Licensed under the Apache License, Version 2.0 (the "License");
//! you may not use this file except in compliance with the License.
//! You may obtain a copy of the License at
//!
//!     http://www.apache.org/licenses/LICENSE-2.0
//!
//! Unless required by applicable law or agreed to in writing, software
//! distributed under the License is distributed on an "AS IS" BASIS,
//! WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
//! See the License for the specific language governing permissions and
//! limitations under the License.

use candle_core::{DType, Device, Result as CandleResult, Tensor};

/// Recursively builds a normalized regular orthogonal Hadamard matrix of dimension `size`.
/// `size` must be a power of 4 (e.g. 4, 16, 64, 256).
/// Computed in FP32 before casting to `dtype` to prevent intermediate rounding drift.
pub fn build_hadamard_matrix(size: usize, device: &Device, dtype: DType) -> CandleResult<Tensor> {
    if size < 4 || !size.is_power_of_two() || (size.trailing_zeros() % 2 != 0) {
        return Err(candle_core::Error::Msg(format!(
            "Hadamard size must be a power of 4, got {}",
            size
        )));
    }

    // Base H4 matrix:
    // [[ 1,  1,  1, -1],
    //  [ 1,  1, -1,  1],
    //  [ 1, -1,  1,  1],
    //  [-1,  1,  1,  1]]
    let h4_data: [f32; 16] = [
        1.0, 1.0, 1.0, -1.0,
        1.0, 1.0, -1.0, 1.0,
        1.0, -1.0, 1.0, 1.0,
        -1.0, 1.0, 1.0, 1.0,
    ];
    let h4 = Tensor::from_slice(&h4_data, (4, 4), device)?;

    let mut h = h4.clone();
    let mut current_size = 4;
    while current_size < size {
        // Kronecker product: H_new = H x H4
        // shape [current_size, 4, current_size, 4] -> [current_size * 4, current_size * 4]
        let (r1, c1) = h.dims2()?;
        let (r2, c2) = h4.dims2()?;
        let h_exp = h.reshape((r1, 1, c1, 1))?;
        let h4_exp = h4.reshape((1, r2, 1, c2))?;
        h = h_exp
            .broadcast_mul(&h4_exp)?
            .reshape((r1 * r2, c1 * c2))?;
        current_size *= 4;
    }

    // Normalization factor: 1.0 / sqrt(size) computed in FP32 prior to target dtype cast
    let norm_scale = 1.0 / (size as f64).sqrt();
    (h * norm_scale)?.to_dtype(dtype)?.contiguous()
}

/// Rotates activation tensor online using Walsh-Hadamard transform:
/// Input x with last dim `features` is grouped into chunks of `group_size` (256)
/// and multiplied by the orthogonal Hadamard matrix `h`.
pub fn rotate_activation(x: &Tensor, h: &Tensor, group_size: usize) -> CandleResult<Tensor> {
    let orig_shape = x.shape().clone();
    let dims = x.dims();
    let features = dims[dims.len() - 1];

    if features % group_size != 0 {
        return Err(candle_core::Error::Msg(format!(
            "features ({}) must be divisible by group_size ({})",
            features, group_size
        )));
    }

    let n_groups = features / group_size;
    let total_prefix: usize = dims[..dims.len() - 1].iter().product();

    // Ensure contiguity before reshaping for cuBLAS GEMM
    let x_grouped = x.contiguous()?.reshape((total_prefix * n_groups, group_size))?;
    let h_contig = h.contiguous()?;

    // Matrix multiply: [total_prefix * n_groups, group_size] @ [group_size, group_size]
    let rotated = x_grouped.matmul(&h_contig)?;

    // Reshape back to original dimensions
    rotated.reshape(orig_shape)
}

/// Executes an INT8 ConvRot linear layer:
/// output = rotate_activation(x) @ (W_i8 * scale).T + bias
/// Performs weight dequantization (W_i8 * scale) in FP32 before casting to `x.dtype()`.
pub fn int8_convrot_linear(
    x: &Tensor,
    weight_i8: &Tensor,
    weight_scale: &Tensor,
    bias: Option<&Tensor>,
    h_matrix: Option<&Tensor>,
    group_size: usize,
) -> CandleResult<Tensor> {
    // 1. Online activation rotation if Hadamard matrix provided
    let x_in = if let Some(h) = h_matrix {
        rotate_activation(x, h, group_size)?
    } else {
        x.contiguous()?
    };

    let target_dtype = x.dtype();

    // 2. Multiply weight with scale in FP32 for exact dequantization, then cast and transpose
    let w_dequant = weight_i8
        .to_dtype(DType::F32)?
        .broadcast_mul(&weight_scale.to_dtype(DType::F32)?)?
        .to_dtype(target_dtype)?;
    let w_t = w_dequant.t()?.contiguous()?;

    let in_dims = x_in.dims();
    let last_dim = in_dims[in_dims.len() - 1];
    let prefix_len: usize = in_dims[..in_dims.len() - 1].iter().product();
    let x_flat = x_in.contiguous()?.reshape((prefix_len, last_dim))?;
    let mut out_flat = x_flat.matmul(&w_t)?;
    if let Some(b) = bias {
        out_flat = out_flat.broadcast_add(&b.to_dtype(target_dtype)?)?;
    }
    let mut out_shape = in_dims[..in_dims.len() - 1].to_vec();
    out_shape.push(out_flat.dim(candle_core::D::Minus1)?);
    out_flat.reshape(out_shape)
}
