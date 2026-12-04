"""Shared point protocol. Every model sees the same keypoint and visibility rules."""

import json

from .schema import COORDINATES, VISIBILITY


def object_schema(fields):
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


def protocol(image_id, instance_id, animal, target, definitions, transform, *, instructions, shared_schema,
             estimate_occluded=False, confidence_mode="off"):
    width, height = transform["sent_size"]
    unit = COORDINATES[transform["coordinates"]]
    if unit is None:
        grid = f"pixel centers, x=0..{width - 1} and y=0..{height - 1}"
    else:
        grid = f"a normalized scale of 0..{unit} on each axis, spanning the first and last pixel centers"
    nullable = {"type": ["number", "null"]}
    fields = {"x": nullable, "y": nullable, "visibility": {"type": "string", "enum": list(VISIBILITY)}}
    confidence_rule = ""
    field_names = "x, y, and visibility"
    if confidence_mode == "required":
        fields["confidence"] = {"type": "number"}
        confidence_rule = (
            "For every named landmark, report confidence as a number from 0 to 1 inclusive. "
            "Rate how certain you are that its reported coordinates locate the specified landmark. "
            "0 means no confidence and 1 means highest confidence. Give 0 when x and y are null. "
        )
    elif confidence_mode == "legacy_optional":
        # Only used to reproduce the v0.7 cache identity for ordinary runs.
        fields["confidence"] = nullable
        confidence_rule = "Include confidence from 0 to 1 if available, otherwise null. "
    elif confidence_mode != "off":
        raise ValueError("Unknown confidence mode.")
    if "confidence" in fields:
        field_names = "x, y, visibility, and confidence"
    point = object_schema(fields)
    # One shared definition keeps Claude's nullable fields within its strict schema limits.
    point_type = {"$ref": "#/$defs/landmark"} if shared_schema else point
    schema = object_schema({"image": {"type": "string"}, "instance_id": {"type": "string"},
                            "keypoints": object_schema(dict.fromkeys(definitions, point_type))})
    if shared_schema:
        schema["$defs"] = {"landmark": point}
    visibility_rule = "Give null x and y unless visible."
    if estimate_occluded:
        visibility_rule = (
            "For an occluded landmark inside the frame, estimate x and y from visible anatomy when possible, "
            "keeping its visibility occluded. Give null x and y when its position cannot be inferred. "
            "Always give null x and y for invisible or unknown landmarks."
        )
    prompt = (
        f"Locate the requested landmarks on one {animal} in this {width} by {height} image. "
        f"Target: {target or 'the subject specified by the researcher'}.\n"
        f"Researcher's annotation instructions:\n{instructions}\n"
        f"Ordered landmark definitions: {json.dumps(definitions, ensure_ascii=False)}.\n"
        "Anatomical left and right are the subject's own. For an ambiguous identity, mark points unknown. "
        f"Return locations using {grid}. The origin is the top left; x increases rightward, y downward. "
        "Mark a visible landmark visible, a hidden landmark occluded, an out-of-view landmark invisible, "
        f"and an ambiguous one unknown. {visibility_rule} "
        f"{confidence_rule}"
        f"Return one JSON object with image={json.dumps(image_id)}, instance_id={json.dumps(instance_id)}, "
        f"and keypoints mapping each exact landmark name to its {field_names}."
    )
    return prompt, schema
