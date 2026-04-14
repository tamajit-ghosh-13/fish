import torch
import torch.nn.functional as F


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        target_layer.register_forward_hook(self.save_activation)
        target_layer.register_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output.detach()

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate_heatmap(self, image_tensor, target_class):
        self.model.eval()
        output = self.model(image_tensor)
        self.model.zero_grad()
        target = output[0, target_class]
        target.backward()
        weights = self.gradients[0].mean(dim=[1, 2])
        heatmap = (weights.view(-1, 1, 1) * self.activations[0]).sum(dim=0)
        heatmap = F.relu(heatmap)
        heatmap = heatmap / (heatmap.max() + 1e-8)
        return heatmap.cpu().detach().numpy()
