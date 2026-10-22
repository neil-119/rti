use candle_core::{DType, Device, Result};
use rti_runner::inference::hadamard::{build_hadamard_matrix, rotate_activation};

#[test]
fn test_hadamard_properties() -> Result<()> {
    #[cfg(feature = "cuda")]
    let dev = Device::new_cuda(0).unwrap_or(Device::Cpu);
    #[cfg(not(feature = "cuda"))]
    let dev = Device::Cpu;

    println!("Testing Hadamard matrix generation on {:?}", dev);

    // Test sizes 4, 16, 64, 256
    for &size in &[4, 16, 64, 256] {
        let h = build_hadamard_matrix(size, &dev, DType::F32)?;
        assert_eq!(h.dims2()?, (size, size));

        // Orthogonality check: H @ H.T == I
        let ht = h.t()?;
        let identity_approx = h.matmul(&ht)?;
        let eye = candle_core::Tensor::eye(size, DType::F32, &dev)?;

        let diff = (identity_approx - eye)?.abs()?.max_all()?.to_scalar::<f32>()?;
        println!("  Size {}: max deviation from identity = {:.2e}", size, diff);
        assert!(diff < 1e-4, "Hadamard matrix must be orthogonal");
    }

    // Test activation rotation
    let h256 = build_hadamard_matrix(256, &dev, DType::F32)?;
    let x = candle_core::Tensor::randn(0.0f32, 1.0f32, (1, 10, 512), &dev)?;
    let x_rot = rotate_activation(&x, &h256, 256)?;
    assert_eq!(x_rot.dims3()?, (1, 10, 512));

    // Rotating twice by orthogonal symmetric H gives the original x
    let x_back = rotate_activation(&x_rot, &h256, 256)?;
    let rec_diff = (x - x_back)?.abs()?.max_all()?.to_scalar::<f32>()?;
    println!("  Rotation invertibility: max diff = {:.2e}", rec_diff);
    assert!(rec_diff < 1e-4, "Double rotation must reconstruct input");

    Ok(())
}
