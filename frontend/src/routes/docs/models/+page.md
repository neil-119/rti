# Models

RTI Studio currently presents a prototype model-selection interface. The runner does not yet download model files or execute inference.

## Model Catalog

The prototype catalog groups planned models by capability and readiness state:

- **Installed**: The model is downloaded to your Local Runner and ready for inference.
- **Not Installed**: The model is supported but not yet acquired.
- **Unsupported**: The model requires hardware or software capabilities that your current Runner lacks.

These states are design placeholders, not verified runner inventory. Model downloading remains disabled.

## Supported Formats

Potential future formats under consideration include:

- **Safetensors** for diffusion models and LoRAs.
- **GGUF** for quantized language models.
- **Diffusers** directory structures.

No format is supported by the current runner implementation yet.
