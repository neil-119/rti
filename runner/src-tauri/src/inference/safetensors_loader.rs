//! Custom SafeTensors loader supporting signed INT8 (ConvRot), BF16, and F32 tensors for Candle.
//! Enables streaming layer evaluation on NVIDIA RTX 5090 directly via memory-mapping.

use std::fs::File;
use std::path::Path;
use candle_core::{DType, Device, Result as CandleResult, Tensor};
use memmap2::Mmap;
use safetensors::SafeTensors;

/// Memory-mapped `.safetensors` reader.
///
/// Field drop order is critical: `tensors` borrows from `_mmap` via a self-referential
/// `'static` lifetime and MUST be declared first so Rust drops `tensors` before unmapping `_mmap`.
pub struct SafeTensorsFile {
    tensors: SafeTensors<'static>,
    _mmap: Mmap,
}

impl SafeTensorsFile {
    pub fn open<P: AsRef<Path>>(path: P) -> CandleResult<Self> {
        let p = path.as_ref();
        crate::model_store::ModelStore::validate_safetensors_extension(p)
            .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
        crate::model_store::ModelStore::validate_safetensors_binary_header(p)
            .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
        let file = File::open(p)?;
        // SAFETY: Read-only mapping of an immutable model checkpoint file.
        let mmap = unsafe { Mmap::map(&file)? };
        // SAFETY: `tensors` is declared before `_mmap`, so `tensors` is always dropped
        // before `_mmap` is unmapped, and `SafeTensorsFile` never moves/replaces `_mmap`.
        let mmap_ref: &'static [u8] = unsafe { std::mem::transmute(&mmap[..]) };
        let tensors = SafeTensors::deserialize(mmap_ref)
            .map_err(|e| candle_core::Error::Msg(format!("SafeTensors deserialization error: {}", e)))?;
        Ok(Self {
            tensors,
            _mmap: mmap,
        })
    }

    /// Returns true if a tensor with the given name exists in the file.
    pub fn contains(&self, name: &str) -> bool {
        self.tensors.tensor(name).is_ok()
    }

    /// Returns the shape of a tensor in the file
    pub fn tensor_shape(&self, name: &str) -> CandleResult<Vec<usize>> {
        let view = self.tensors.tensor(name)
            .map_err(|e| candle_core::Error::Msg(format!("Tensor '{}' not found: {}", name, e)))?;
        Ok(view.shape().to_vec())
    }

    /// Returns the native SafeTensors storage dtype of a tensor without decoding it.
    pub fn tensor_dtype(&self, name: &str) -> CandleResult<safetensors::Dtype> {
        let view = self.tensors.tensor(name)
            .map_err(|e| candle_core::Error::Msg(format!("Tensor '{}' not found: {}", name, e)))?;
        Ok(view.dtype())
    }

    /// Returns all tensor names in the file
    pub fn tensor_names(&self) -> Vec<String> {
        self.tensors.names().into_iter().map(|s| s.to_string()).collect()
    }

    /// Loads a tensor and multiplies by `.scale_weight` if present (for FP8 scaled models like UMT5)
    pub fn load_scaled_tensor(&self, name: &str, device: &Device, target_dtype: DType) -> CandleResult<Tensor> {
        let t = self.load_tensor(name, device, target_dtype)?;
        let scale_name = format!("{}.scale_weight", name);
        if let Ok(scale) = self.load_tensor(&scale_name, device, target_dtype) {
            t.broadcast_mul(&scale)
        } else {
            Ok(t)
        }
    }

    /// Loads an INT8/U8 tensor onto `device` as raw `U8` bytes without any float conversion.
    /// For INT8 tensors the bytes hold two's-complement values (`b >= 128` means `b - 256`).
    pub fn load_raw_u8(&self, name: &str, device: &Device) -> CandleResult<Tensor> {
        let view = self.tensors.tensor(name)
            .map_err(|e| candle_core::Error::Msg(format!("Tensor '{}' not found: {}", name, e)))?;
        match view.dtype() {
            safetensors::Dtype::I8 | safetensors::Dtype::U8 => Tensor::from_slice(view.data(), view.shape(), device),
            other => Err(candle_core::Error::Msg(format!(
                "Tensor '{}' has dtype {:?}; expected I8 or U8 for raw byte loading",
                name, other
            ))),
        }
    }

    /// Loads a tensor onto `device` with the desired `target_dtype`.
    /// Handles INT8 (signed 8-bit integers) by streaming raw bytes into a GPU U8 tensor
    /// and executing the parallel two's-complement signed float transform on CUDA.
    pub fn load_tensor(&self, name: &str, device: &Device, target_dtype: DType) -> CandleResult<Tensor> {
        let view = self.tensors.tensor(name)
            .map_err(|e| candle_core::Error::Msg(format!("Tensor '{}' not found: {}", name, e)))?;

        let shape = view.shape();
        let num_elements: usize = shape.iter().product();
        let ptr = view.data().as_ptr();

        match view.dtype() {
            safetensors::Dtype::I8 => {
                // INT8: each byte represents a signed two's complement integer in [-128, 127].
                // Load byte array into GPU as U8:
                let u8_tensor = Tensor::from_slice(view.data(), shape, device)?;
                // Convert on CUDA: signed = (b >= 128) ? (b - 256) : b
                let f32_tensor = u8_tensor.to_dtype(DType::F32)?;
                let is_neg = f32_tensor.ge(128.0f64)?;
                let offset = (is_neg.to_dtype(DType::F32)? * 256.0)?;
                let signed_f32 = (f32_tensor - offset)?;
                signed_f32.to_dtype(target_dtype)
            }
            safetensors::Dtype::BF16 => {
                let align = std::mem::align_of::<half::bf16>();
                let t = if (ptr as usize) % align == 0 {
                    // SAFETY: `ptr` is verified aligned to `bf16` and `view.data()` holds at least `num_elements` elements in bounds of `_mmap`.
                    let slice: &[half::bf16] = unsafe {
                        std::slice::from_raw_parts(ptr as *const half::bf16, num_elements)
                    };
                    Tensor::from_slice(slice, shape, device)?
                } else {
                    let mut vec = vec![half::bf16::ZERO; num_elements];
                    // SAFETY: `vec` has `view.data().len()` allocated bytes and cannot overlap the read-only mmap region.
                    unsafe {
                        std::ptr::copy_nonoverlapping(ptr, vec.as_mut_ptr() as *mut u8, view.data().len());
                    }
                    Tensor::from_slice(&vec, shape, device)?
                };
                if t.dtype() != target_dtype {
                    t.to_dtype(target_dtype)
                } else {
                    Ok(t)
                }
            }
            safetensors::Dtype::F32 => {
                let align = std::mem::align_of::<f32>();
                let t = if (ptr as usize) % align == 0 {
                    // SAFETY: `ptr` is verified aligned to `f32` and `view.data()` holds at least `num_elements` elements in bounds of `_mmap`.
                    let slice: &[f32] = unsafe {
                        std::slice::from_raw_parts(ptr as *const f32, num_elements)
                    };
                    Tensor::from_slice(slice, shape, device)?
                } else {
                    let mut vec = vec![0.0f32; num_elements];
                    // SAFETY: `vec` has `view.data().len()` allocated bytes and cannot overlap the read-only mmap region.
                    unsafe {
                        std::ptr::copy_nonoverlapping(ptr, vec.as_mut_ptr() as *mut u8, view.data().len());
                    }
                    Tensor::from_slice(&vec, shape, device)?
                };
                if t.dtype() != target_dtype {
                    t.to_dtype(target_dtype)
                } else {
                    Ok(t)
                }
            }
            safetensors::Dtype::F16 => {
                let align = std::mem::align_of::<half::f16>();
                let t = if (ptr as usize) % align == 0 {
                    // SAFETY: `ptr` is verified aligned to `f16` and `view.data()` holds at least `num_elements` elements in bounds of `_mmap`.
                    let slice: &[half::f16] = unsafe {
                        std::slice::from_raw_parts(ptr as *const half::f16, num_elements)
                    };
                    Tensor::from_slice(slice, shape, device)?
                } else {
                    let mut vec = vec![half::f16::ZERO; num_elements];
                    // SAFETY: `vec` has `view.data().len()` allocated bytes and cannot overlap the read-only mmap region.
                    unsafe {
                        std::ptr::copy_nonoverlapping(ptr, vec.as_mut_ptr() as *mut u8, view.data().len());
                    }
                    Tensor::from_slice(&vec, shape, device)?
                };
                if t.dtype() != target_dtype {
                    t.to_dtype(target_dtype)
                } else {
                    Ok(t)
                }
            }
            safetensors::Dtype::U8 => {
                let t = Tensor::from_slice(view.data(), shape, device)?;
                if t.dtype() != target_dtype {
                    t.to_dtype(target_dtype)
                } else {
                    Ok(t)
                }
            }
            safetensors::Dtype::F8_E4M3 => {
                let mut lut = [0.0f32; 256];
                for b in 0..=255u8 {
                    let sign = (b >> 7) & 1;
                    let exp = (b >> 3) & 0x0f;
                    let mant = b & 0x07;
                    let sign_mult = if sign == 1 { -1.0f32 } else { 1.0f32 };
                    lut[b as usize] = if exp == 0 {
                        sign_mult * (2.0f32).powi(-6) * (mant as f32 / 8.0)
                    } else if exp == 15 && mant == 7 {
                        0.0f32 // map NaN to 0 for numerical safety
                    } else {
                        sign_mult * (2.0f32).powi(exp as i32 - 7) * (1.0 + mant as f32 / 8.0)
                    };
                }
                let raw_bytes = view.data();
                let mut f32_vec = Vec::with_capacity(num_elements);
                for &b in raw_bytes {
                    f32_vec.push(lut[b as usize]);
                }
                let t = Tensor::from_vec(f32_vec, shape, device)?;
                if t.dtype() != target_dtype {
                    t.to_dtype(target_dtype)
                } else {
                    Ok(t)
                }
            }
            dtype => Err(candle_core::Error::Msg(format!("Unsupported SafeTensors dtype {:?}", dtype))),
        }
    }
}
