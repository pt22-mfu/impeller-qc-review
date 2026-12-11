"""Lightweight Grad-CAM overlay generator for the locked MobileNetV2 defect classifier."""
import io
from pathlib import Path

import numpy as np
from PIL import Image


def _to_rgb_pil(image_data):
    """Decode bytes, file path, or PIL.Image into an RGB PIL.Image."""
    if isinstance(image_data, (str, Path)):
        raw_bytes = Path(image_data).read_bytes()
        return Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    if isinstance(image_data, bytes):
        return Image.open(io.BytesIO(image_data)).convert("RGB")
    if isinstance(image_data, Image.Image):
        return image_data.convert("RGB")
    raise ValueError(f"Unsupported image input type: {type(image_data)}")


def _apply_jet_colormap(norm_map: np.ndarray) -> np.ndarray:
    """Map a [0, 1] 2D float array to uint8 RGB using a smooth jet-style palette."""
    v = np.clip(norm_map, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * v - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * v - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * v - 1.0), 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    return (rgb * 255.0).astype(np.uint8)


def _failure(alpha: float, reason: str) -> dict:
    return {
        "success": False,
        "overlay_image": None,
        "overlay_png_bytes": None,
        "heatmap": None,
        "target_layer": None,
        "alpha": float(alpha),
        "reason": reason,
    }


def _find_backbone_and_target(keras, model, preferred_layer_name: str):
    """Locate the nested MobileNetV2 backbone and its target 4D convolutional layer."""
    backbone_idx = None
    backbone = None
    for idx, layer in enumerate(model.layers):
        if isinstance(layer, keras.Model):
            backbone_idx = idx
            backbone = layer
            break

    if backbone is None:
        return None, None, None, None

    target_layer = None
    for layer in backbone.layers:
        if layer.name == preferred_layer_name:
            target_layer = layer
            break

    if target_layer is None:
        for layer in reversed(backbone.layers):
            shape = getattr(layer, "output_shape", None)
            if isinstance(shape, tuple) and len(shape) == 4:
                target_layer = layer
                break

    if target_layer is None:
        return backbone_idx, backbone, None, None

    if target_layer is backbone.layers[-1]:
        conv_extractor = backbone
    else:
        conv_extractor = keras.Model(inputs=backbone.inputs, outputs=target_layer.output)

    return backbone_idx, backbone, target_layer.name, conv_extractor


def generate_gradcam_overlay(
    image_data,
    model=None,
    model_path="outputs/mobilenetv2/defect_mobilenetv2.keras",
    alpha=0.45,
    layer_name="out_relu",
    eligibility_result=None,
):
    """Generate a Grad-CAM heatmap overlay for defect_mobilenetv2.keras without retraining.

    Returns a dictionary containing `success`, `overlay_image` (PIL.Image), `overlay_png_bytes`,
    `heatmap` (2D float32 numpy array in [0, 1]), `target_layer`, `alpha`, and `reason`.
    """
    if eligibility_result is not None and not eligibility_result.get("accepted", True):
        return _failure(alpha, "Stage 1 eligibility rejected image; Grad-CAM skipped.")

    try:
        import tensorflow as tf
        from tensorflow import keras
    except ImportError as exc:
        return _failure(alpha, f"TensorFlow unavailable for Grad-CAM: {exc}")

    try:
        if model is None:
            resolved_path = Path(model_path)
            if not resolved_path.is_file():
                return _failure(alpha, f"Defect model not found at {resolved_path}")
            model = keras.models.load_model(resolved_path)

        backbone_idx, backbone, resolved_layer_name, conv_extractor = _find_backbone_and_target(
            keras, model, layer_name
        )
        if backbone is None or conv_extractor is None:
            return _failure(alpha, "Could not locate nested MobileNetV2 convolutional layer.")

        orig_pil = _to_rgb_pil(image_data)
        resized = orig_pil.resize((160, 160), Image.Resampling.BILINEAR)
        x_tensor = tf.convert_to_tensor(
            np.expand_dims(np.asarray(resized, dtype=np.float32), axis=0),
            dtype=tf.float32,
        )

        # Apply embedded outer preprocessing layers before the MobileNetV2 backbone
        for layer in model.layers[:backbone_idx]:
            if isinstance(layer, keras.layers.InputLayer):
                continue
            x_tensor = layer(x_tensor, training=False)

        post_layers = model.layers[backbone_idx + 1 :]
        if not post_layers:
            return _failure(alpha, "Model has no classification head after backbone.")

        conv_outputs = conv_extractor(x_tensor, training=False)

        with tf.GradientTape() as tape:
            tape.watch(conv_outputs)

            h = conv_outputs
            for layer in post_layers[:-1]:
                if isinstance(layer, keras.layers.Dropout):
                    continue
                h = layer(h, training=False)

            final_layer = post_layers[-1]
            # Use pre-sigmoid logit when final layer is Dense so confident predictions retain gradients
            if isinstance(final_layer, keras.layers.Dense):
                kernel = tf.convert_to_tensor(final_layer.kernel)
                score = tf.matmul(h, kernel)
                if final_layer.use_bias and final_layer.bias is not None:
                    score = tf.nn.bias_add(score, tf.convert_to_tensor(final_layer.bias))
            else:
                score = final_layer(h, training=False)

            target_score = score[:, 0]

        grads = tape.gradient(target_score, conv_outputs)
        if grads is None:
            return _failure(alpha, "Grad-CAM gradients were None.")

        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        heatmap_tf = tf.tensordot(conv_outputs[0], pooled_grads, axes=([2], [0]))
        heatmap_tf = tf.nn.relu(heatmap_tf)
        heatmap_np = heatmap_tf.numpy().astype(np.float32)

        max_val = float(np.max(heatmap_np))
        if max_val > 1e-8:
            heatmap_np = heatmap_np / max_val
        else:
            heatmap_np = np.zeros_like(heatmap_np, dtype=np.float32)

        heatmap_uint8 = (np.clip(heatmap_np, 0.0, 1.0) * 255.0).astype(np.uint8)
        upsampled = (
            Image.fromarray(heatmap_uint8, mode="L")
            .resize(orig_pil.size, Image.Resampling.BICUBIC)
        )
        upsampled_norm = np.asarray(upsampled, dtype=np.float32) / 255.0
        colored_heatmap = _apply_jet_colormap(upsampled_norm)

        orig_arr = np.asarray(orig_pil, dtype=np.float32)
        blend_alpha = float(np.clip(alpha, 0.0, 1.0))
        blended = (
            (1.0 - blend_alpha) * orig_arr + blend_alpha * colored_heatmap.astype(np.float32)
        )
        overlay_pil = Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8), mode="RGB")

        buf = io.BytesIO()
        overlay_pil.save(buf, format="PNG")

        return {
            "success": True,
            "overlay_image": overlay_pil,
            "overlay_png_bytes": buf.getvalue(),
            "heatmap": heatmap_np,
            "target_layer": f"{backbone.name}/{resolved_layer_name}",
            "alpha": blend_alpha,
            "reason": None,
        }
    except Exception as exc:
        return _failure(alpha, f"Grad-CAM generation failed: {exc}")
