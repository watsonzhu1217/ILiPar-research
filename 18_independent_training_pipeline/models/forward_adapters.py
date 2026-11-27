"""Forward-only adapters preserving historical parameter names and shapes."""

import torch


def image_to_sequence(images, mode):
    if images.ndim != 4 or tuple(images.shape[1:]) != (3, 9, 9):
        raise ValueError("Expected [N,3,9,9]")
    if mode == "correct":
        sequence = images.permute(0, 2, 3, 1).contiguous().reshape(images.shape[0], 27, 9)
    elif mode == "historical":
        sequence = images.reshape(images.shape[0], 27, 9)
    else:
        raise ValueError("temporal mode must be correct or historical")
    return sequence


def forward_logits(model, images):
    output = model(images)
    logits = output[0] if isinstance(output, (tuple, list)) else output
    if not isinstance(logits, torch.Tensor):
        raise TypeError("Model logits must be a Tensor")
    if logits.ndim != 2 or logits.shape != (images.shape[0], 5):
        raise ValueError("Expected [batch_size,5] logits")
    if not torch.isfinite(logits).all():
        raise FloatingPointError("Non-finite logits")
    return logits


def adapt_class(base_cls, kind, temporal_order_mode=None):
    if kind in ("temporal", "canet") and temporal_order_mode not in ("historical", "correct"):
        raise ValueError("Temporal models require explicit temporal_order_mode")
    if kind not in ("temporal", "canet") and temporal_order_mode is not None:
        raise ValueError("Spatial models do not accept temporal_order_mode")

    class Adapted(base_cls):
        def forward(self, images):
            if kind == "none":
                return super().forward(images)
            if kind == "canet":
                seq = image_to_sequence(images, temporal_order_mode)
                h0 = seq.new_zeros(self.num_layers, seq.size(0), self.hidden_size)
                c0 = seq.new_zeros(self.num_layers, seq.size(0), self.hidden_size)
                out, _ = self.lstm(seq, (h0, c0))
                return self.fc3(self.fc2(self.fc1(out[:, -1, :])))
            if kind == "temporal":
                seq = image_to_sequence(images, temporal_order_mode)
                h0 = seq.new_zeros(self.num_layers, seq.size(0), self.hidden_size)
                if hasattr(self, "lstm"):
                    c0 = seq.new_zeros(self.num_layers, seq.size(0), self.hidden_size)
                    temporal, _ = self.lstm(seq, (h0, c0))
                else:
                    temporal, _ = self.gru(seq, h0)
                temporal = self.fc1(temporal[:, -1, :])
            spatial = torch.cat((self.branch1(images), self.branch2(images), self.branch3(images)), 1)
            spatial = self.conv(spatial)
            spatial = self.avgpool(spatial)
            spatial = self.dropout(torch.flatten(spatial, 1))
            spatial = self.fc(spatial) if kind == "spatial" else self.fc2(spatial)
            return spatial if kind == "spatial" else (spatial + temporal) * 0.5

    Adapted.__name__ = f"Round18{base_cls.__name__}{temporal_order_mode or ''}"
    return Adapted
