
import json
import statistics

INPUT_FILE = "videos/output/engine_video_test.json"
OUTLIER_LIMIT = 15

print("=" * 55)
print("MEDIA OS - CROP FRAMING QUALITY ANALYZER V1.1")
print("=" * 55)

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    data = json.load(file)

positions = data["crop_positions"]
valid = [item for item in positions if item.get("face_bbox") is not None]

if not valid:
    raise RuntimeError("No face bounding box data found.")


def percentage(value):
    return round(value * 100, 2)


horizontal_positions = []
vertical_positions = []
face_width_ratios = []
face_height_ratios = []
visibility_results = []
diagnostics = []

for index, item in enumerate(positions):

    face = item.get("face_bbox")
    if face is None:
        continue

    crop_x = item["crop_x"]
    crop_y = item["crop_y"]
    crop_width = item["crop_width"]
    crop_height = item["crop_height"]

    face_x = face["x"]
    face_y = face["y"]
    face_w = face["w"]
    face_h = face["h"]

    center_x = face_x + face_w / 2
    center_y = face_y + face_h / 2

    normalized_x = (center_x - crop_x) / crop_width
    normalized_y = (center_y - crop_y) / crop_height

    face_width_ratio = face_w / crop_width
    face_height_ratio = face_h / crop_height

    visible_width = max(
        0,
        min(face_x + face_w, crop_x + crop_width)
        - max(face_x, crop_x)
    )

    visible_height = max(
        0,
        min(face_y + face_h, crop_y + crop_height)
        - max(face_y, crop_y)
    )

    face_area = face_w * face_h
    visibility = (
        visible_width * visible_height / face_area
        if face_area > 0 else 0
    )

    horizontal_positions.append(normalized_x)
    vertical_positions.append(normalized_y)
    face_width_ratios.append(face_width_ratio)
    face_height_ratios.append(face_height_ratio)
    visibility_results.append(visibility)

    previous_face_id = (
        positions[index - 1].get("face_id")
        if index > 0 else None
    )

    current_face_id = item.get("face_id")

    speaker_switch = (
        index > 0
        and current_face_id is not None
        and previous_face_id is not None
        and current_face_id != previous_face_id
    )

    severity = max(0.20 - normalized_x, normalized_x - 0.80, 0)

    if severity > 0:
        diagnostics.append({
            "severity": severity,
            "timestamp": item.get("timestamp"),
            "face_id": current_face_id,
            "speaker_priority": item.get("speaker_priority"),
            "speaker_switch": speaker_switch,
            "position": normalized_x,
            "visibility": visibility,
            "crop": (crop_x, crop_y, crop_width, crop_height),
            "face": (face_x, face_y, face_w, face_h)
        })


print("\nDATA")
print("-" * 35)
print("Total frames:", len(positions))
print("Frames with detected face:", len(valid))
print("Face detection coverage:",
      percentage(len(valid) / len(positions)), "%")


print("\nFACE POSITION")
print("-" * 35)
print("Average horizontal:",
      percentage(statistics.mean(horizontal_positions)), "%")
print("Minimum horizontal:",
      percentage(min(horizontal_positions)), "%")
print("Maximum horizontal:",
      percentage(max(horizontal_positions)), "%")
print("Average vertical:",
      percentage(statistics.mean(vertical_positions)), "%")


print("\nFACE SIZE")
print("-" * 35)
print("Average face width:",
      percentage(statistics.mean(face_width_ratios)), "% of crop width")
print("Average face height:",
      percentage(statistics.mean(face_height_ratios)), "% of crop height")


print("\nFACE VISIBILITY")
print("-" * 35)
print("Average visible face:",
      percentage(statistics.mean(visibility_results)), "%")

fully_visible = sum(v >= 0.99 for v in visibility_results)
partially_visible = sum(v < 0.99 for v in visibility_results)

print("Fully visible:", fully_visible)
print("Partially cropped:", partially_visible)


horizontal_outliers = sum(
    x < 0.20 or x > 0.80
    for x in horizontal_positions
)

vertical_outliers = sum(
    y < 0.15 or y > 0.85
    for y in vertical_positions
)

small_faces = sum(
    h < 0.08 for h in face_height_ratios
)

print("\nFRAMING WARNINGS")
print("-" * 35)
print("Horizontal outliers:", horizontal_outliers)
print("Vertical outliers:", vertical_outliers)
print("Small faces:", small_faces)


print("\nWORST 15 HORIZONTAL OUTLIERS")
print("-" * 55)

diagnostics.sort(key=lambda item: item["severity"], reverse=True)

for number, item in enumerate(diagnostics[:OUTLIER_LIMIT], 1):

    timestamp = item["timestamp"]

    print(f"\n#{number} | Time: {timestamp:.2f}s")
    print("Face ID:", item["face_id"])
    print("Speaker priority:", item["speaker_priority"])
    print("Face ID changed from previous frame:", item["speaker_switch"])
    print("Horizontal center:", percentage(item["position"]), "%")
    print("Face visibility:", percentage(item["visibility"]), "%")
    print("Crop (x, y, w, h):", item["crop"])
    print("Face (x, y, w, h):", item["face"])


print("\n" + "=" * 55)
print("DIAGNOSTIC ANALYSIS COMPLETE")
print("=" * 55)
