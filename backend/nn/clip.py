import torch


class _CLIPTextModelCompatibility(torch.nn.Module):
    """Keep Forge checkpoint and LoRA paths for flattened CLIP text models."""

    def __init__(self, text_model):
        super().__init__()
        self.text_model = text_model
        self.config = text_model.config

    def forward(self, *args, **kwargs):
        return self.text_model(*args, **kwargs)


class IntegratedCLIP(torch.nn.Module):
    def __init__(self, cls, config, add_text_projection=False):
        super().__init__()
        self.transformer = cls(config)
        if not hasattr(self.transformer, "text_model"):
            self.transformer = _CLIPTextModelCompatibility(self.transformer)
        self.logit_scale = torch.nn.Parameter(torch.tensor(4.6055))

        if add_text_projection:
            embed_dim = config.hidden_size
            self.transformer.text_projection = torch.nn.Linear(embed_dim, embed_dim, bias=False)
