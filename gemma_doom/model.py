import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForImageTextToText, AutoProcessor

from gemma_doom.demos import CONTROLS

N_CONTROLS = len(CONTROLS)
N_WEAPON_CLASSES = 9
HIDDEN = 2560

LORA_TARGETS = r".*language_model.*(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
IMAGE_MARKER = chr(60) + chr(124) + "image" + chr(124) + chr(62)
AUDIO_MARKER = "<|audio|>"
ACTION_TAG = "<|act|>"


def window_to_text(window):
    parts = []
    for i, action in enumerate(window.past_actions):
        parts.append(IMAGE_MARKER + AUDIO_MARKER + window.statuses[i])
        parts.append(ACTION_TAG + action)
    parts.append(IMAGE_MARKER + AUDIO_MARKER + window.statuses[-1])
    return "".join(parts)


class GemmaDoomPolicy(nn.Module):
    def __init__(
        self,
        model_id="google/gemma-4-E4B-it",
        device="mps",
        lora_rank=64,
        lora_alpha=128,
        dtype=torch.bfloat16,
        use_kernels=None,
        use_gradient_checkpointing=False,
    ):
        super().__init__()
        if use_kernels is None:
            use_kernels = os.environ.get("GD_USE_KERNELS", "1") != "0"
        self.proc = AutoProcessor.from_pretrained(model_id)
        base = AutoModelForImageTextToText.from_pretrained(
            model_id,
            dtype=dtype,
            use_kernels=use_kernels,
            allow_all_kernels=use_kernels,
            attn_implementation={"language_model": "sdpa", "vision_tower": "sdpa", "audio_tower": "eager"},
        )
        if use_gradient_checkpointing:
            base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            base.enable_input_require_grads()
        lora = LoraConfig(
            r=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=0.0,
            bias="none",
            target_modules=LORA_TARGETS,
        )
        self.model = get_peft_model(base, lora)
        self.backbone = self.model.base_model.model.model
        self.model.print_trainable_parameters()
        self.control_head = nn.Sequential(nn.Linear(HIDDEN, 512), nn.GELU(), nn.Linear(512, N_CONTROLS))
        self.weapon_head = nn.Sequential(nn.Linear(HIDDEN, 512), nn.GELU(), nn.Linear(512, N_WEAPON_CLASSES))
        self.target_device = device
        self.to(device)
        self.control_head.float()
        self.weapon_head.float()

    def _heads(self, inputs, out):
        h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        am = inputs["attention_mask"]
        idx = am.sum(dim=1) - 1
        h_last = h[torch.arange(h.shape[0], device=h.device), idx].float()
        return self.control_head(h_last), self.weapon_head(h_last)

    def _collate(self, windows):
        texts = [window_to_text(w) for w in windows]
        has_audio = any(w.audio is not None for w in windows)
        images = [[Image.fromarray(f) for f in w.frames] for w in windows]
        if has_audio:
            max_len = max(len(a) for w in windows if w.audio for a in w.audio)
            audio = [[np.pad(a, (0, max_len - len(a))) if len(a) < max_len else a for a in w.audio] for w in windows]
        else:
            audio = None
        inputs = self.proc(text=texts, images=images, audio=audio, return_tensors="pt", padding=True)
        return {k: v.to(self.target_device) for k, v in inputs.items()}

    def prepare_batch(self, windows):
        ctrl_target = torch.tensor(
            np.array([np.asarray(w.target_controls) for w in windows]),
            dtype=torch.float32,
            device=self.target_device,
        )
        wep_target = torch.tensor([w.target_weapon for w in windows], dtype=torch.long, device=self.target_device)
        inputs = self._collate(windows)
        return inputs, ctrl_target, wep_target

    def train_prepared(self, inputs, ctrl_target, wep_target):
        out = self.backbone(**inputs, use_cache=False)
        ctrl_logits, wep_logits = self._heads(inputs, out)
        loss = F.binary_cross_entropy_with_logits(ctrl_logits, ctrl_target) + F.cross_entropy(
            wep_logits, wep_target
        )
        return loss

    def train_batch(self, windows):
        inputs, ctrl_target, wep_target = self.prepare_batch(windows)
        return self.train_prepared(inputs, ctrl_target, wep_target)

    @torch.no_grad()
    def predict(self, window, sample=False):
        preds = self.predict_batch([window], sample=sample)
        return preds[0]

    @torch.no_grad()
    def predict_batch(self, windows, batch=8, sample=False):
        was_training = self.training
        self.eval()
        preds = []
        for i in range(0, len(windows), batch):
            chunk = windows[i : i + batch]
            inputs = self._collate(chunk)
            out = self.backbone(**inputs, use_cache=False)
            ctrl_logits, wep_logits = self._heads(inputs, out)
            probs = torch.sigmoid(ctrl_logits)
            if sample:
                controls = torch.bernoulli(probs)
            else:
                controls = (probs > 0.5)
            controls = controls.cpu().numpy().astype(bool)
            if sample:
                weapons = torch.multinomial(torch.softmax(wep_logits, dim=-1), 1).squeeze(-1)
            else:
                weapons = wep_logits.argmax(dim=-1)
            weapons = weapons.cpu().numpy()
            preds.extend(zip(controls, weapons.tolist()))
        if was_training:
            self.train()
        return preds

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def save(self, out_dir):
        import os

        os.makedirs(out_dir, exist_ok=True)
        self.model.save_pretrained(os.path.join(out_dir, "adapter"))
        torch.save(
            {
                "control_head": self.control_head.state_dict(),
                "weapon_head": self.weapon_head.state_dict(),
            },
            os.path.join(out_dir, "heads.pt"),
        )

    def load(self, in_dir):
        import os
        from pathlib import Path

        from peft.utils import set_peft_model_state_dict
        from safetensors.torch import load_file

        adapter_path = Path(in_dir) / "adapter" / "adapter_model.safetensors"
        set_peft_model_state_dict(self.model, load_file(str(adapter_path)))
        heads = torch.load(Path(in_dir) / "heads.pt", map_location="cpu", weights_only=True)
        self.control_head.load_state_dict(heads["control_head"])
        self.weapon_head.load_state_dict(heads["weapon_head"])
