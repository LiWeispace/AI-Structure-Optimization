import copy
import numpy as np
import scipy.ndimage as ndimage
import torch
import torch.nn.functional as F


class Preprocessing(torch.nn.Module):
    def __init__(self, input_dims, output_dim):
        super(Preprocessing, self).__init__()
        self.input_dims = input_dims
        self.output_dim = output_dim

        self.preprocessing_modules = torch.nn.ModuleList()
        for _ in input_dims:
            module = MeanMapper(output_dim)
            self.preprocessing_modules.append(module)

    def forward(self, features):
        _features = []
        for module, feature in zip(self.preprocessing_modules, features):
            _features.append(module(feature))
        return torch.stack(_features, dim=1)


class MeanMapper(torch.nn.Module):
    def __init__(self, preprocessing_dim):
        super(MeanMapper, self).__init__()
        self.preprocessing_dim = preprocessing_dim

    def forward(self, features):
        features = features.reshape(len(features), 1, -1)
        return F.adaptive_avg_pool1d(features, self.preprocessing_dim).squeeze(1)


class Aggregator(torch.nn.Module):
    def __init__(self, target_dim):
        super(Aggregator, self).__init__()
        self.target_dim = target_dim

    def forward(self, features):
        """Returns reshaped and average pooled features."""
        features = features.reshape(len(features), 1, -1)
        features = F.adaptive_avg_pool1d(features, self.target_dim)
        return features.reshape(len(features), -1)


class RescaleSegmentor:
    def __init__(self, device, target_size=288):
        self.device = device
        self.target_size = target_size
        self.smoothing = 4

    def convert_to_segmentation(self, patch_scores):
        with torch.no_grad():
            if isinstance(patch_scores, np.ndarray):
                patch_scores = torch.from_numpy(patch_scores)
            _scores = patch_scores.to(self.device)
            _scores = _scores.unsqueeze(1)
            _scores = F.interpolate(
                _scores, size=self.target_size, mode="bilinear", align_corners=False
            )
            _scores = _scores.squeeze(1)
            patch_scores = _scores.cpu().numpy()
        return [ndimage.gaussian_filter(patch_score, sigma=self.smoothing) for patch_score in patch_scores]


class NetworkFeatureAggregator(torch.nn.Module):
    """Enhanced feature extraction for both traditional CNN and Transformer models."""

    def __init__(self, backbone, layers_to_extract_from, device, train_backbone=False):
        super(NetworkFeatureAggregator, self).__init__()
        self.layers_to_extract_from = layers_to_extract_from
        self.backbone = backbone
        self.device = device
        self.train_backbone = train_backbone
       
        # check model types
        self.is_dinov2 = self._detect_dinov2_model(backbone)
        self.is_transformer = hasattr(backbone, 'blocks') or hasattr(backbone, 'layers')
       
        if not hasattr(backbone, "hook_handles"):
            self.backbone.hook_handles = []
        self._clear_hooks()
        self.outputs = {}

        for extract_layer in layers_to_extract_from:
            self._register_hook(extract_layer)

        self.to(self.device)

    def _detect_dinov2_model(self, model):
        model_class_name = model.__class__.__name__
        return (
            'dinov2' in model_class_name.lower() or
            'DinoVisionTransformer' in model_class_name or
            hasattr(model, 'patch_embed') and hasattr(model, 'blocks') and hasattr(model, 'norm')
        )

    def _clear_hooks(self):
        for handle in self.backbone.hook_handles:
            handle.remove()
        self.backbone.hook_handles.clear()

    def forward(self, images, eval=True):
        self.outputs.clear()
       
        if self.train_backbone and not eval:
            self.backbone.train()
            output = self.backbone(images)
        else:
            self.backbone.eval()
            with torch.no_grad():
                try:
                    if self.is_dinov2:
                        if hasattr(self.backbone, 'forward_features'):
                            output = self.backbone.forward_features(images)
                        else:
                            output = self.backbone(images)
                    else:
                        output = self.backbone(images)
                except LastLayerToExtractReachedException:
                    pass
       
        return self.outputs

    def feature_dimensions(self, input_shape):
        """Calculate the feature dimensions of all layers"""
        _input = torch.ones([1] + list(input_shape)).to(self.device)
        _output = self(_input)
        return [_output[layer].shape[1] for layer in self.layers_to_extract_from]

    def _register_hook(self, layer_name):
        """Register feature extraction hooks"""
        module = self._find_module(layer_name)
       
        if module is not None:
            forward_hook = ForwardHook(
                self.outputs,
                layer_name,
                self.layers_to_extract_from[-1],
                is_dinov2=self.is_dinov2
            )
           
            if isinstance(module, torch.nn.Sequential):
                hook = module[-1].register_forward_hook(forward_hook)
            else:
                hook = module.register_forward_hook(forward_hook)
           
            self.backbone.hook_handles.append(hook)
        else:
            available_modules = [name for name, _ in self.backbone.named_modules()]
            raise ValueError(
                f"Module {layer_name} not found in the model. "
                f"Available modules include: {available_modules[:10]}..."
            )
   
    def _find_module(self, module_name):
        """A universal module lookup method that supports multiple model structures"""
        # Processing the block structure of DINOv2
        if module_name.startswith('blocks.'):
            try:
                block_idx = int(module_name.split('.')[1])
                if hasattr(self.backbone, 'blocks'):
                    if isinstance(self.backbone.blocks, torch.nn.ModuleList):
                        if block_idx < len(self.backbone.blocks):
                            return self.backbone.blocks[block_idx]
                    elif hasattr(self.backbone.blocks, '__getitem__'):
                        return self.backbone.blocks[block_idx]
            except (ValueError, IndexError, AttributeError):
                pass
       
        for name, module in self.backbone.named_modules():
            if name == module_name:
                return module
            elif '.' in module_name:
                parts = module_name.split('.')
                if name == parts[0]:
                    return self._find_nested_module(module, '.'.join(parts[1:]))
       
        return None
   
    def _find_nested_module(self, parent_module, nested_name):
        if '.' not in nested_name:
            return getattr(parent_module, nested_name, None)
       
        parts = nested_name.split('.', 1)
        child_module = getattr(parent_module, parts[0], None)
        if child_module is None:
            return None
       
        return self._find_nested_module(child_module, parts[1])


class ForwardHook:
    def __init__(self, hook_dict, layer_name: str, last_layer_to_extract: str, is_dinov2: bool = False):
        self.hook_dict = hook_dict
        self.layer_name = layer_name
        self.is_dinov2 = is_dinov2
        self.raise_exception_to_break = copy.deepcopy(
            layer_name == last_layer_to_extract
        )

    def __call__(self, module, input, output):
        if self.is_dinov2:
            processed_output = self._process_dinov2_output(output)
        else:
            processed_output = self._process_standard_output(output)
       
        self.hook_dict[self.layer_name] = processed_output
       
        if self.raise_exception_to_break:
            raise LastLayerToExtractReachedException()
       
        return None
   
    def _process_dinov2_output(self, output):
        """Processing the output format of the DINOv2 model"""
        if isinstance(output, dict):
            if 'x_norm_patchtokens' in output:
                return output['x_norm_patchtokens']
            elif 'x_prenorm' in output:
                x = output['x_prenorm']
                if x.shape[1] > 1:  # Make sure there are tokens to remove
                    return x[:, 1:]  # Remove the first token
                return x
            else:
                return output
        else:
            return self._process_transformer_tensor(output)
   
    def _process_standard_output(self, output):
        """Processing standard model output"""
        if isinstance(output, torch.Tensor):
            # Check if it is in transformer output format [B, N, D]
            if len(output.shape) == 3:
                return self._process_transformer_tensor(output)
       
        return output
   
    def _process_transformer_tensor(self, tensor):
        """處理transformer格式的tensor，移除class token"""
        if len(tensor.shape) == 3 and tensor.shape[1] > 1:
            # [B, N+1, D] -> [B, N, D] 
            seq_len = tensor.shape[1]
            patch_num = seq_len - 1
            if patch_num > 0:
                sqrt_patch = int(patch_num ** 0.5)
                if sqrt_patch * sqrt_patch == patch_num:
                    return tensor[:, 1:]  # Remove class token
       
        return tensor


class LastLayerToExtractReachedException(Exception):
    pass