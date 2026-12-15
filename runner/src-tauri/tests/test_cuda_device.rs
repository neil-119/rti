use candle_core::{Device, Result, Tensor};

#[ignore = "requires local model weights/GPU"]
#[test]
fn test_cuda_device_allocation() -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        let device = Device::new_cuda(0)?;
        println!("Successfully created Candle CUDA Device: {:?}", device);

        let a = Tensor::randn(0.0f32, 1.0f32, (1024, 1024), &device)?;
        let b = Tensor::randn(0.0f32, 1.0f32, (1024, 1024), &device)?;
        let c = a.matmul(&b)?;

        let sum: f32 = c.sum_all()?.to_scalar()?;
        println!("CUDA Tensor matmul completed! Sum: {}", sum);
        assert!(device.is_cuda());
        Ok(())
    }

    #[cfg(not(feature = "cuda"))]
    {
        println!("CUDA feature not enabled in test");
        Ok(())
    }
}
