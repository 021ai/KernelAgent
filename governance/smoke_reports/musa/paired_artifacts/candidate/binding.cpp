#include <torch/extension.h>
#include <ATen/ATen.h>

void launch_swiglu(const float* gate, const float* up, float* out, int64_t n);

torch::Tensor swiglu_forward(torch::Tensor gate, torch::Tensor up) {
    TORCH_CHECK(gate.is_musa(), "gate must be a MUSA tensor");
    TORCH_CHECK(up.is_musa(), "up must be a MUSA tensor");
    TORCH_CHECK(gate.scalar_type() == torch::kFloat32, "gate must be float32");
    TORCH_CHECK(up.scalar_type() == torch::kFloat32, "up must be float32");
    TORCH_CHECK(gate.sizes() == up.sizes(), "gate and up must have same shape");

    auto gate_c = gate.contiguous();
    auto up_c = up.contiguous();
    auto out = torch::empty_like(gate_c);
    int64_t n = gate_c.numel();

    launch_swiglu(gate_c.data_ptr<float>(), up_c.data_ptr<float>(),
                  out.data_ptr<float>(), n);
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("kernel_function", &swiglu_forward, "Fused SwiGLU activation");
}
