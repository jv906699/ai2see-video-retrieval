
import torch
import torch.nn.functional as F

from transformers import CLIPModel, CLIPProcessor


MODEL_NAME = "openai/clip-vit-base-patch32"


class CLIPEncoder:

    def __init__(self, model_name=MODEL_NAME):

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        print(f"Loading CLIP model: {model_name}")
        print(f"Using device: {self.device}")

        self.model = CLIPModel.from_pretrained(model_name)
        self.processor = CLIPProcessor.from_pretrained(model_name)

        self.model.to(self.device)
        self.model.eval()

        print("CLIP model loaded successfully.")

    @torch.inference_mode()
    def encode_images(self, images):

        inputs = self.processor(
            images=images,
            return_tensors="pt"
        )

        pixel_values = inputs["pixel_values"].to(self.device)

        vision_output = self.model.vision_model(
            pixel_values=pixel_values
        )

        features = self.model.visual_projection(
            vision_output.pooler_output
        )

        features = F.normalize(features, p=2, dim=-1)

        return features.cpu()

    @torch.inference_mode()
    def encode_texts(self, texts):

        inputs = self.processor(
            text=texts,
            padding=True,
            truncation=True,
            return_tensors="pt"
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        text_output = self.model.text_model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"]
        )

        features = self.model.text_projection(
            text_output.pooler_output
        )

        features = F.normalize(features, p=2, dim=-1)

        return features.cpu()
